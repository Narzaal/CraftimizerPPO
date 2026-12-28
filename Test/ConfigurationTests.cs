using Craftimizer.Plugin;

namespace Craftimizer.Test;

[TestClass]
public sealed class ConfigurationTests
{
    private readonly DirectoryInfo folder = Directory.CreateTempSubdirectory("CraftimizerPPO-");
    private string ConfigFile => Path.Combine(folder.FullName, "CraftimizerPPO.json");

    [TestCleanup]
    public void Cleanup() => folder.Delete(recursive: true);

    [DataTestMethod]
    [DataRow(null)]
    [DataRow("")]
    [DataRow("  \r\n\t")]
    [DataRow("null")]
    [DataRow("{}")]
    public void FirstRunUsesDefaultsAndCanSave(string? initialJson)
    {
        if (initialJson is not null)
            File.WriteAllText(ConfigFile, initialJson);

        var config = Configuration.Load(ConfigFile, warning => Assert.Fail(warning));
        Assert.IsTrue(config.EnableSynthHelper);
        Assert.AreEqual(1, config.SynthHelperStepCount);
        config.SynthHelperSolverConfig = config.SynthHelperSolverConfig with { Algorithm = SolverAlgorithm.PPO };
        config.AddMacro(new Macro { Name = "Test", Actions = [ActionType.Reflect] });
        var saved = Configuration.Load(ConfigFile, warning => Assert.Fail(warning));
        Assert.AreEqual(SolverAlgorithm.PPO, saved.SynthHelperSolverConfig.Algorithm);
        Assert.AreEqual(ActionType.Reflect, saved.Macros.Single().Actions.Single());
        Assert.AreEqual(1, folder.GetFiles().Length);
    }

    [TestMethod]
    public void CorruptJsonIsPreservedBeforeSavingDefaults()
    {
        const string broken = "{\"Macros\":[";
        File.WriteAllText(ConfigFile, broken);
        var warnings = new List<string>();
        var config = Configuration.Load(ConfigFile, warnings.Add);
        Assert.AreEqual(1, warnings.Count);
        Assert.IsTrue(config.EnableSynthHelper);
        config.Save();
        Assert.AreEqual(broken, File.ReadAllText(folder.GetFiles("*.bak").Single().FullName));
        Assert.IsTrue(Configuration.Load(ConfigFile, message => Assert.Fail(message)).EnableSynthHelper);
    }

    [TestMethod]
    public void SerializationFailureKeepsLastValidSettings()
    {
        const string previous = "{\"EnableSynthHelper\":false}";
        File.WriteAllText(ConfigFile, previous);
        var config = Configuration.Load(ConfigFile, warning => Assert.Fail(warning));
        Assert.IsFalse(config.EnableSynthHelper);
        Assert.ThrowsException<System.Text.Json.JsonException>(() =>
            config.AddMacro(new Macro { Actions = [(ActionType)255] }));
        Assert.AreEqual(previous, File.ReadAllText(ConfigFile));
    }
}
