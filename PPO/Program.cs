using System.Text.Json;
using Craftimizer.Simulator;
using Craftimizer.Solver;

if (args.Length < 5)
    throw new ArgumentException("patterns.json stats.json episodes seed model-dir [model-dir ...]");

var recipes = JsonDocument.Parse(File.ReadAllText(args[0])).RootElement;
var profile = JsonDocument.Parse(File.ReadAllText(args[1])).RootElement;
var stats = new CharacterStats
{
    Level = profile.GetProperty("level").GetInt32(),
    Control = profile.GetProperty("control").GetInt32(),
    Craftsmanship = profile.GetProperty("craftsmanship").GetInt32(),
    CP = profile.GetProperty("cp").GetInt32(),
    HasSplendorousBuff = profile.GetProperty("splendor").GetBoolean(),
    IsSpecialist = profile.GetProperty("is_specialist").GetBoolean(),
    CanUseManipulation = true
};
int episodes = int.Parse(args[2]);
int seed = int.Parse(args[3]);

bool finish = Environment.GetEnvironmentVariable("PPO_RAW") != "1";
foreach (string dir in args.Skip(4))
{
    var config = SolverConfig.SynthHelperDefault with
    {
        ActionPool = Environment.GetEnvironmentVariable("PPO_POOL") switch
        {
            "full" => [.. Solver.Solver_PpoActions, Craftimizer.Simulator.Actions.ActionType.DaringTouch],
            "safe" => Solver.Solver_PpoActions.Except(SolverConfig.RiskyActions).ToArray(),
            "risk" => [.. Solver.Solver_PpoActions.Except(SolverConfig.InefficientActions), Craftimizer.Simulator.Actions.ActionType.DaringTouch],
            _ => SolverConfig.RandomizedActionPool,
        },
        PpoModelPath = Path.Combine(dir, "policy.onnx"),
        PpoVecNormPath = Path.Combine(dir, "vecnorm.json"),
    };
    using var policy = new PpoPolicy(config, Environment.CurrentDirectory);
    var rows = new List<(int Index, bool Expert, bool Success, bool Target, int Steps)>();
    foreach (var r in recipes.EnumerateArray())
    {
        int Read(string key) => r.GetProperty(key).GetInt32();
        var index = Read("index");
        var recipe = new RecipeInfo
        {
            CanHq = r.GetProperty("CanHq").GetBoolean(),
            ClassJobLevel = Read("ClassJobLevel"), IsExpert = r.GetProperty("IsExpert").GetBoolean(),
            MaxProgress = Read("Difficulty") * Read("DifficultyFactor") / 100,
            MaxQuality = r.GetProperty("CanHq").GetBoolean() || Read("RequiredQuality") > 0
                ? Read("Quality") * Read("QualityFactor") / 100 : 0,
            MaxDurability = Read("Durability") * Read("DurabilityFactor") / 100,
            RequiredQuality = Read("RequiredQuality"), ConditionsFlag = (ushort)Read("ConditionsFlag"),
            ProgressDivider = Read("ProgressDivider"), ProgressModifier = Read("ProgressModifier"),
            QualityDivider = Read("QualityDivider"), QualityModifier = Read("QualityModifier"),
        };
        int target = r.GetProperty("CanHq").GetBoolean() ? recipe.MaxQuality : recipe.RequiredQuality;
        for (int n = 0; n < episodes; n++)
        {
            var state = new SimulationState(new SimulationInput(stats, recipe, seed: seed + index * 10000 + n));
            var sim = new Simulator { State = state };
            while (!sim.IsComplete && state.ActionCount < 120 && policy.Predict(state, finish) is { } action)
            {
                var (response, next) = sim.Execute(state, action);
                if (response != ActionResponse.UsedAction)
                    throw new InvalidOperationException($"{action} rejected: {response}");
                state = next;
            }
            bool success = state.Progress >= recipe.MaxProgress && state.Quality >= recipe.RequiredQuality;
            rows.Add((index, recipe.IsExpert, success, success && state.Quality >= target, state.ActionCount));
        }
    }
    foreach (bool expert in new[] { false, true })
    {
        var subset = rows.Where(x => x.Expert == expert).ToList();
        if (subset.Count == 0) continue;
        Console.WriteLine($"{dir} expert={expert} n={subset.Count} success={subset.Count(x => x.Success)} target={subset.Count(x => x.Target)} steps={subset.Average(x => x.Steps):F2} over29={subset.Count(x => x.Steps > 29)}");
        Console.WriteLine(string.Join(" ", subset.Where(x => !x.Target).GroupBy(x => x.Index).Select(g => $"{g.Key}:{g.Count(x => !x.Success)}/{g.Count()}")));
    }
}
