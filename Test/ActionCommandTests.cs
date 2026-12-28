using Craftimizer.Utils;

namespace Craftimizer.Test;

[TestClass]
public sealed class ActionCommandTests
{
    private static string FrenchName(ActionType action) => action switch
    {
        ActionType.HastyTouch => "Ouvrage hâtif",
        ActionType.DaringTouch => "Ouvrage audacieux",
        ActionType.BasicTouch => "Ouvrage de base",
        _ => throw new ArgumentOutOfRangeException(nameof(action))
    };

    [DataTestMethod]
    [DataRow(ActionType.HastyTouch, false, "/ac \"Ouvrage hâtif\"")]
    [DataRow(ActionType.DaringTouch, false, "/ac \"Ouvrage hâtif\"")]
    [DataRow(ActionType.DaringTouch, true, "/ac \"Ouvrage hâtif\" <wait.3>")]
    [DataRow(ActionType.BasicTouch, true, "/ac \"Ouvrage de base\" <wait.3>")]
    public void UsesLocalizedButtonName(ActionType action, bool includeWait, string expected) =>
        Assert.AreEqual(expected, ActionCommand.Format(action, FrenchName, includeWait));

    [TestMethod]
    public void UpgradedSuggestionKeepsItsOwnPotencyAndUsesBaseButton()
    {
        var state = new SimulationState(new SimulationInput(
            new CharacterStats { Level = 100, CP = 597, Craftsmanship = 5848, Control = 5526 },
            new RecipeInfo
            {
                IsExpert = true, ClassJobLevel = 100, MaxProgress = 11250, MaxQuality = 31520,
                MaxDurability = 60, RequiredQuality = 31500, ConditionsFlag = 1523,
                ProgressDivider = 180, QualityDivider = 180, ProgressModifier = 100, QualityModifier = 100
            }))
        {
            StepCount = 9, Progress = 9928, Quality = 1419, Durability = 30,
            Condition = Condition.Robust, ActiveEffects = new Effects { Expedience = 1, InnerQuiet = 3 }
        };
        using var policy = new PpoPolicy(new SolverConfig { ActionPool = [ActionType.HastyTouch, ActionType.DaringTouch] });
        var suggested = policy.Predict(state);
        Assert.AreEqual(ActionType.DaringTouch, suggested);
        var action = suggested.GetValueOrDefault();
        Assert.AreEqual(150, action.Base().Efficiency(new SimulatorNoRandom { State = state }));
        Assert.AreEqual("/ac \"Ouvrage hâtif\"", ActionCommand.Format(action, FrenchName));
        Assert.AreEqual("/ac \"Hasty Touch\"", ActionCommand.Format(action, a => a == ActionType.HastyTouch ? "Hasty Touch" : "Daring Touch"));
        state.ActiveEffects.Expedience = 0;
        Assert.AreEqual(ActionType.HastyTouch, policy.Predict(state));
    }
}
