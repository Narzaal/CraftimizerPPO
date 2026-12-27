namespace Craftimizer.Test.Solver;

[TestClass]
public class PpoPolicyTests
{
    private static SimulationState CreateState(int quality = 1000, int required = 0)
    {
        var stats = new CharacterStats { Level = 100, CP = 700, Craftsmanship = 5000, Control = 5000 };
        var recipe = new RecipeInfo
        {
            ClassJobLevel = 100, ConditionsFlag = 15, MaxProgress = 1000, MaxDurability = 60,
            MaxQuality = quality, CanHq = required == 0 && quality > 0, RequiredQuality = required,
            ProgressDivider = 100, QualityDivider = 100, ProgressModifier = 100, QualityModifier = 100
        };
        return new SimulationState(new SimulationInput(stats, recipe, seed: 1));
    }

    private static PpoPolicy Policy(params ActionType[] pool) => new(new SolverConfig { ActionPool = pool });

    [TestMethod]
    public void EmptyPoolDoesNotFallBackToReflect()
    {
        using var policy = Policy();
        Assert.IsNull(policy.Predict(CreateState()));
    }

    [TestMethod]
    public void ObservationUsesRequiredQualityAndNoQualityCases()
    {
        var state = CreateState(3000, 1000);
        state.Quality = 1000;
        var obs = Craftimizer.Solver.Solver.BuildObservation(state);
        Assert.AreEqual(82, obs.Length);
        Assert.AreEqual(1f, obs[23]);
        Assert.AreEqual(1f, obs[25]);
        Assert.AreEqual(1f, obs[63]);
        Assert.AreEqual(0f, obs[75]);
        Assert.AreEqual(1f, obs[76]);
        obs = Craftimizer.Solver.Solver.BuildObservation(CreateState(0));
        Assert.AreEqual(1f, obs[23]);
        Assert.AreEqual(0f, obs[25]);
        Assert.AreEqual(0f, obs[78]);
        Assert.IsTrue(obs.All(float.IsFinite));
    }

    [TestMethod]
    public void PliantAndRobustUseDiscountedCosts()
    {
        var state = CreateState();
        state.CP = 4;
        state.Condition = Condition.Pliant;
        var sim = new SimulatorNoRandom { State = state };
        var (response, next) = sim.Execute(state, ActionType.CarefulSynthesis);
        Assert.AreEqual(ActionResponse.UsedAction, response);
        Assert.AreEqual(0, next.CP);
        state.Condition = Condition.Robust;
        Assert.AreEqual(ActionResponse.NotEnoughCP, sim.Execute(state, ActionType.BasicTouch).Response);
        next = sim.Execute(state, ActionType.BasicSynthesis).NewState;
        Assert.AreEqual(55, next.Durability);
        Assert.AreEqual(Condition.Sturdy, next.Condition);
    }

    [TestMethod]
    public void FinishCanSpendLastDurabilityAfterRequiredQuality()
    {
        using var policy = Policy(ActionType.BasicSynthesis, ActionType.BasicTouch);
        var state = CreateState(3000, 500);
        state.Progress = 800;
        state.Durability = 20;
        Assert.AreEqual(ActionType.BasicTouch, policy.Predict(state));
        var sim = new SimulatorNoRandom();
        state = sim.Execute(state, ActionType.BasicTouch).NewState;
        Assert.AreEqual(ActionType.BasicSynthesis, policy.Predict(state));
        state = sim.Execute(state, ActionType.BasicSynthesis).NewState;
        Assert.AreEqual(0, state.Durability);
        Assert.IsNull(policy.Predict(state));
    }

    [TestMethod]
    public void HastySlotRespectsExpedienceAndPool()
    {
        var state = CreateState();
        state.ActiveEffects.Expedience = 1;
        using var policy = Policy(ActionType.HastyTouch, ActionType.DaringTouch);
        Assert.AreEqual(ActionType.DaringTouch, policy.Predict(state));
        using var restricted = Policy(ActionType.HastyTouch);
        Assert.IsNull(restricted.Predict(state));
    }

    [TestMethod]
    public async Task SolverHonoursLastAllowedStep()
    {
        var config = new SolverConfig
        {
            Algorithm = SolverAlgorithm.PPO, ActionPool = [ActionType.BasicSynthesis], MaxStepCount = 31
        };
        var state = CreateState();
        state.ActionCount = 30;
        using var solver = new Craftimizer.Solver.Solver(config, state);
        solver.Start();
        var result = await solver.GetTask();
        Assert.AreEqual(1, result.Actions.Count);
        Assert.AreEqual(31, result.State.ActionCount);
    }
}
