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
    public void ModelAndStatisticsFollowPluginUpdates()
    {
        var root = Path.Combine(Path.GetTempPath(), "CraftimizerPPO");
        var current = Path.Combine(root, "2.9.0.3");
        var old = Path.Combine(root, "2.9.0.2", "data");
        foreach (var data in new[] { "data", old, Path.Combine(AppContext.BaseDirectory, "data") })
        {
            var config = new SolverConfig
            {
                PpoModelPath = Path.Combine(data, "policy.onnx"),
                PpoVecNormPath = Path.Combine(data, "vecnorm.json")
            };
            var (model, stats) = PpoPolicy.ResolvePaths(config, current);
            Assert.AreEqual(Path.Combine(current, "data", "policy.onnx"), model);
            Assert.AreEqual(Path.Combine(current, "data", "vecnorm.json"), stats);
        }
    }

    [TestMethod]
    public void AbsoluteCustomPathsRemainUnchanged()
    {
        var config = new SolverConfig
        {
            PpoModelPath = Path.Combine(Path.GetTempPath(), "custom", "policy.onnx"),
            PpoVecNormPath = Path.Combine(Path.GetTempPath(), "custom", "stats.json")
        };
        var (model, stats) = PpoPolicy.ResolvePaths(config, AppContext.BaseDirectory);
        Assert.AreEqual(config.PpoModelPath, model);
        Assert.AreEqual(config.PpoVecNormPath, stats);
    }

    [TestMethod]
    public async Task HelperEmitsFirstActionFromRelativePathInSeparateInstallation()
    {
        var folder = Directory.CreateTempSubdirectory("Craftimizer-test-");
        try
        {
            var data = folder.CreateSubdirectory("data");
            foreach (var file in new[] { "policy.onnx", "vecnorm.json" })
                File.Copy(Path.Combine(AppContext.BaseDirectory, "data", file), Path.Combine(data.FullName, file));

            var config = SolverConfig.SynthHelperDefault with
            {
                Algorithm = SolverAlgorithm.PPO, MaxStepCount = 1,
                PpoModelPath = Path.Combine("data", "policy.onnx"), PpoVecNormPath = null,
                ActionPool = [.. Craftimizer.Solver.Solver.Solver_PpoActions, ActionType.DaringTouch]
            };
            var recipe = new RecipeInfo
            {
                ClassJobLevel = 100, IsExpert = true, CanHq = false, ConditionsFlag = 1523,
                MaxProgress = 11250, MaxQuality = 31520, RequiredQuality = 31500, MaxDurability = 60,
                QualityDivider = 180, ProgressDivider = 180, QualityModifier = 100, ProgressModifier = 100
            };
            var stats = new CharacterStats
            {
                Level = 100, Craftsmanship = 5848, Control = 5526, CP = 649, CanUseManipulation = true
            };
            var state = new SimulationState(new SimulationInput(stats, recipe));
            using var solver = new Craftimizer.Solver.Solver(config, state) { PpoBaseDirectory = folder.FullName };
            var suggestions = new List<ActionType>();
            solver.OnNewAction += suggestions.Add;
            solver.Start();
            var result = await solver.GetTask();
            Assert.AreEqual(1, suggestions.Count);
            Assert.AreEqual(result.Actions[0], suggestions[0]);
            Assert.AreEqual(ActionResponse.UsedAction, new SimulatorNoRandom().Execute(state, suggestions[0]).Response);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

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
