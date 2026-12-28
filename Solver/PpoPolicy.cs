using Craftimizer.Simulator;
using Craftimizer.Simulator.Actions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Craftimizer.Solver;

/// <summary>One reusable ONNX actor and its training-time observation statistics.</summary>
public sealed class PpoPolicy : IDisposable
{
    private readonly InferenceSession session;
    private readonly string observationKey;
    private readonly string maskKey;
    private readonly float[] mean;
    private readonly float[] std;
    private readonly float clip;
    private readonly HashSet<ActionType> pool;
    private readonly bool deterministic;

    // Register once for this plugin's managed ONNX assembly, before its first native call.
    // The Windows system runtime can have an incompatible API version.
    public static void UseBundledRuntime(string pluginDirectory)
    {
        var path = Path.GetFullPath("onnxruntime.dll", pluginDirectory);
        var library = new Lazy<nint>(() => NativeLibrary.Load(path));
        NativeLibrary.SetDllImportResolver(typeof(InferenceSession).Assembly, (name, _, _) =>
            name.Equals("onnxruntime", StringComparison.OrdinalIgnoreCase) ||
            name.Equals("onnxruntime.dll", StringComparison.OrdinalIgnoreCase)
                ? library.Value : nint.Zero);
    }

    // Dalamud loads assemblies from memory. Only the host knows the actual installation directory.
    internal static (string Model, string Statistics) ResolvePaths(SolverConfig config, string baseDirectory)
    {
        var model = config.PpoModelPath;
        var statistics = config.PpoVecNormPath;
        var oldData = Path.Combine(AppContext.BaseDirectory, "data");
        if (string.IsNullOrWhiteSpace(model) || IsBundledFile(model, "policy.onnx"))
            model = Path.Combine("data", "policy.onnx");
        if (!string.IsNullOrWhiteSpace(statistics) && IsBundledFile(statistics, "vecnorm.json"))
            statistics = null;

        var path = Path.GetFullPath(model, baseDirectory);
        var norm = string.IsNullOrWhiteSpace(statistics)
            ? Path.Combine(Path.GetDirectoryName(path)!, "vecnorm.json")
            : Path.GetFullPath(statistics, baseDirectory);
        return (path, norm);

        // Recognize defaults saved by older builds, including previous version folders.
        bool IsBundledFile(string file, string name)
        {
            if (!Path.IsPathFullyQualified(file))
                return false;
            if (string.Equals(file, Path.Combine(oldData, name), StringComparison.OrdinalIgnoreCase))
                return true;
            var data = new FileInfo(file).Directory;
            return string.Equals(Path.GetFileName(file), name, StringComparison.OrdinalIgnoreCase)
                && data?.Name.Equals("data", StringComparison.OrdinalIgnoreCase) == true
                && Version.TryParse(data.Parent?.Name, out _)
                && data.Parent?.Parent?.Name.Equals("CraftimizerPPO", StringComparison.OrdinalIgnoreCase) == true;
        }
    }

    public PpoPolicy(SolverConfig config, string? baseDirectory = null)
    {
        pool = [.. config.ActionPool];
        deterministic = config.PpoDeterministic;
        var (path, norm) = ResolvePaths(config, baseDirectory ?? AppContext.BaseDirectory);
        using var doc = JsonDocument.Parse(File.ReadAllText(norm));
        var root = doc.RootElement;
        mean = root.GetProperty("mean").EnumerateArray().Select(v => v.GetSingle()).ToArray();
        var eps = root.TryGetProperty("epsilon", out var epsilon) ? epsilon.GetSingle() : 1e-8f;
        std = root.GetProperty("var").EnumerateArray().Select(v => MathF.Sqrt(v.GetSingle() + eps)).ToArray();
        clip = root.TryGetProperty("clip_obs", out var max) ? max.GetSingle() : 5f;
        if (mean.Length != Solver.PpoObsSize || std.Length != Solver.PpoObsSize || !mean.All(float.IsFinite)
            || std.Any(v => !float.IsFinite(v) || v <= 0) || !float.IsFinite(clip) || clip <= 0)
            throw new InvalidDataException("Invalid PPO observation statistics. Expected 82 means and variances.");

        // One small MLP per decision. A thread pool per session costs more than inference.
        using var options = new SessionOptions { IntraOpNumThreads = 1, InterOpNumThreads = 1 };
        session = new InferenceSession(path, options);
        try
        {
            observationKey = session.InputMetadata.Keys.Single(k => k.Contains("obs", StringComparison.OrdinalIgnoreCase));
            maskKey = session.InputMetadata.Keys.Single(k => k.Contains("mask", StringComparison.OrdinalIgnoreCase));
            if (session.InputMetadata[observationKey].Dimensions[^1] != mean.Length
                || session.InputMetadata[maskKey].Dimensions[^1] != Solver.PolicyActions.Length
                || session.OutputMetadata["logits"].Dimensions[^1] != Solver.PolicyActions.Length)
                throw new InvalidDataException("Expected 82 PPO observations and 35 action scores.");
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    // The trained Hasty Touch slot becomes Daring Touch under Expedience.
    private static ActionType Resolve(ActionType action, in SimulationState state) =>
        action == ActionType.HastyTouch && state.ActiveEffects.Expedience > 0
            ? ActionType.DaringTouch : action;

    public ActionType? Predict(in SimulationState state, bool useFinish = true)
    {
        var sim = new SimulatorNoRandom { State = state };
        if (sim.IsComplete)
            return null;

        var actions = Solver.PolicyActions;
        var mask = new float[actions.Length];
        var recipe = state.Input.Recipe;
        var target = recipe.QualityTarget;
        var probe = new SimulatorNoRandom();
        int remaining = recipe.MaxProgress - state.Progress;
        for (int i = 0; i < actions.Length; i++)
        {
            var a = Resolve(actions[i], state);
            if (!pool.Contains(a) || !a.Base().CanUse(sim))
                continue;
            mask[i] = 1;
            if (!useFinish || sim.CalculateSuccessRate(a.Base().SuccessRate(sim)) < 100)
                continue;

            // Probe only guaranteed actions. Never consume the craft's random stream.
            var next = probe.ExecuteUnchecked(state, a);
            if (next.Progress >= recipe.MaxProgress)
            {
                if (next.Quality >= target)
                    return a;
                if (next.Quality < recipe.RequiredQuality)
                    mask[i] = 0;
            }
            else if (next.Durability <= 0)
                mask[i] = 0;
        }
        if (!mask.Contains(1f))
            return null;

        if (useFinish && remaining <= 10 * state.Input.BaseProgressGain)
        {
            var finalProbe = new SimulatorNoRandom();
            // Close a craft in two actions when the first reaches the quality target
            // and the second can finish even without a lucky condition.
            for (int i = 0; i < actions.Length; i++)
            {
                if (mask[i] == 0) continue;
                var first = Resolve(actions[i], state);
                if (sim.CalculateSuccessRate(first.Base().SuccessRate(sim)) < 100)
                    continue;
                var next = probe.ExecuteUnchecked(state, first);
                if (next.Quality < target || probe.IsComplete)
                    continue;
                foreach (var last in actions)
                {
                    if (!last.Base().IncreasesProgress || !pool.Contains(last)
                        || !last.Base().CanUse(probe) || probe.CalculateSuccessRate(last.Base().SuccessRate(probe)) < 100)
                        continue;
                    if (finalProbe.ExecuteUnchecked(next, last).Progress >= recipe.MaxProgress)
                        return first;
                }
            }
        }

        var obs = Solver.BuildObservation(state);
        for (int i = 0; i < obs.Length; i++)
            obs[i] = Math.Clamp((obs[i] - mean[i]) / std[i], -clip, clip);

        var inputs = new[]
        {
            NamedOnnxValue.CreateFromTensor(observationKey, new DenseTensor<float>(obs, [1, obs.Length])),
            NamedOnnxValue.CreateFromTensor(maskKey, new DenseTensor<float>(mask, [1, mask.Length])),
        };
        using var results = session.Run(inputs, ["logits"]);
        var logits = results[0].AsTensor<float>();
        int best = -1;
        float max = float.NegativeInfinity;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i] == 0) continue;
            float score = logits.GetValue(i);
            if (!float.IsFinite(score))
                throw new InvalidDataException("Non-finite PPO score for a legal action.");
            // Gumbel-max samples the masked categorical distribution.
            if (!deterministic)
                score -= (float)Math.Log(-Math.Log(Math.Max(double.Epsilon, Random.Shared.NextDouble())));
            if (score > max)
            {
                best = i;
                max = score;
            }
        }
        return Resolve(actions[best], state);
    }

    public void Dispose() => session.Dispose();
}
