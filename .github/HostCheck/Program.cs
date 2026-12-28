using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using Craftimizer.Simulator;
using Craftimizer.Simulator.Actions;
using Craftimizer.Solver;

// The host executable and unpacked plugin deliberately live in different directories.
var pluginDir = Path.GetFullPath(args.Single());
var resolver = new AssemblyDependencyResolver(Path.Join(pluginDir, "CraftimizerPPO.dll"));
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var path = resolver.ResolveAssemblyToPath(name);
    if (path == null)
        return null;
    using var stream = File.OpenRead(path);
    return context.LoadFromStream(stream);
};

VerifySuggestion(pluginDir);

[MethodImpl(MethodImplOptions.NoInlining)]
static void VerifySuggestion(string directory)
{
    if (typeof(SolverConfig).Assembly.Location.Length != 0)
        throw new InvalidOperationException("The solver must be loaded from memory.");

    PpoPolicy.UseBundledRuntime(directory);
    var config = SolverConfig.SynthHelperDefault with
    {
        Algorithm = SolverAlgorithm.PPO,
        ActionPool = [.. Solver.Solver_PpoActions, ActionType.DaringTouch]
    };
    var recipe = new RecipeInfo
    {
        IsExpert = true, ClassJobLevel = 100, MaxProgress = 11250, MaxQuality = 31520, MaxDurability = 60,
        RequiredQuality = 31500, CanHq = false, ConditionsFlag = 1523, ProgressDivider = 180, QualityDivider = 180,
        ProgressModifier = 100, QualityModifier = 100
    };
    var stats = new CharacterStats
    {
        Level = 100, CP = 649, Craftsmanship = 5848, Control = 5526, CanUseManipulation = true
    };
    var state = new SimulationState(new SimulationInput(stats, recipe));
    using var cts = new CancellationTokenSource();
    using var solver = new Solver(config, state) { PpoBaseDirectory = directory, Token = cts.Token };
    var suggestions = new List<ActionType>();
    solver.OnNewAction += action =>
    {
        suggestions.Add(action);
        cts.Cancel(); // The helper only needs the first recommendation.
    };
    solver.Start();
    solver.GetSafeTask().GetAwaiter().GetResult();

    var first = suggestions.Single();
    if (new SimulatorNoRandom().Execute(state, first).Response != ActionResponse.UsedAction)
        throw new InvalidOperationException("Illegal first suggestion.");
    using var process = Process.GetCurrentProcess();
    var native = Path.Join(directory, "onnxruntime.dll");
    if (!process.Modules.Cast<ProcessModule>().Any(m => string.Equals(m.FileName, native, StringComparison.OrdinalIgnoreCase)))
        throw new InvalidOperationException("Bundled ONNX Runtime not loaded.");
    Console.WriteLine($"First legal suggestion: {first}");
}
