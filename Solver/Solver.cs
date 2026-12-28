using Craftimizer.Simulator;
using Craftimizer.Simulator.Actions;
using System.Diagnostics;

namespace Craftimizer.Solver;

public sealed class Solver : IDisposable
{
    public SolverConfig Config { get; }
    public SimulationState State { get; }
    public CancellationToken Token { get; init; }
    public string? PpoBaseDirectory { get; init; }
    private SolverSolution? Solution { get; set; }
    public SolverSolution? SanitizedSolution => Solution.HasValue ? Solution.Value with { ActionEnumerable = Solution.Value.Actions.SelectMany(SolverSolution.SanitizeCombo) } : null;

    public bool IsStarted => CompletionTask != null;
    public bool IsCompletedSuccessfully => Solution.HasValue;
    public bool IsCompleted => CompletionTask?.IsCompleted ?? false;

    private Func<Task<SolverSolution>> SearchFunc { get; }
    private MCTSConfig MCTSConfig => new(Config);
    private Task? CompletionTask { get; set; }

    private int progress;
    private int maxProgress;
    private int progressStage;

    // In iterative algorithms, the value can be reset back to 0 (and progress stage increases by 1)
    // In other algorithms, the value increases monotonically.
    public int ProgressValue => progress;
    // Maximum ProgressValue value.
    public int ProgressMax => maxProgress;
    // Always increases by 1 when ProgressValue is reset. Set to null if the algorithm is not iterative.
    public int? ProgressStage
    {
        get
        {
            var stage = progressStage;
            return stage == -1 ? null : stage;
        }
    }

    public bool IsIndeterminate => progress == 0 && progressStage == 0;

    public delegate void LogDelegate(string text);
    public delegate void NewActionDelegate(ActionType action);
    public delegate void SolutionDelegate(SolverSolution solution);

    // Print to console or plugin log.
    public event LogDelegate? OnLog;

    // Display as notification.
    public event LogDelegate? OnWarn;

    // Always called when a new step is generated.
    public event NewActionDelegate? OnNewAction;

    // Called when the solver can provide a "probable" solution.
    // OnNewAction actions precede these proposed solutions. Purely visual.
    public event SolutionDelegate? OnSuggestSolution;

    public Solver(in SolverConfig config, in SimulationState state)
    {
        Config = config;
        State = state;

        (SearchFunc, var hasProgressStage) = ((Func<Task<SolverSolution>>, bool))(Config.Algorithm switch
        {
            SolverAlgorithm.Oneshot => (SearchOneshot, false),
            SolverAlgorithm.OneshotForked => (SearchOneshotForked, false),
            SolverAlgorithm.Stepwise => (SearchStepwise, true),
            SolverAlgorithm.StepwiseForked => (SearchStepwiseForked, true),
            SolverAlgorithm.StepwiseGenetic => (SearchStepwiseGenetic, true),
            SolverAlgorithm.Raphael => (SearchRaphael, true),
			SolverAlgorithm.PPO => (SearchPPO, true),
            _ => throw new ArgumentOutOfRangeException(nameof(config), config, $"Invalid algorithm: {config.Algorithm}")
        });

        progressStage = hasProgressStage ? 0 : -1;
    }

    public void Start()
    {
        if (IsStarted)
            throw new InvalidOperationException("Solver has already started.");

        CompletionTask = RunTask();
    }

    private async Task RunTask()
    {
        Token.ThrowIfCancellationRequested();

        progress = 0;
        Solution = await SearchFunc().ConfigureAwait(false);
    }

    public async Task<SolverSolution> GetTask()
    {
        if (!IsStarted)
            throw new InvalidOperationException("Solver has not started.");

        await CompletionTask!.ConfigureAwait(false);

        return SanitizedSolution!.Value;
    }

    public async Task<SolverSolution?> GetSafeTask()
    {
        try
        {
            return await GetTask().ConfigureAwait(false);
        }
        catch (AggregateException e)
        {
            e.Flatten().Handle(ex => ex is OperationCanceledException);
        }
        catch (OperationCanceledException)
        {

        }
        return null;
    }

    public void TryWait()
    {
        if (IsStarted && !IsCompleted)
            GetSafeTask().Wait();
    }

    public void Dispose()
    {
        CompletionTask?.Dispose();
    }

    private void InvokeNewAction(ActionType action)
    {
        foreach (var sanitizedAction in SolverSolution.SanitizeCombo(action))
            OnNewAction?.Invoke(sanitizedAction);
    }

    private void ResetProgress()
    {
        if (!ProgressStage.HasValue)
            throw new InvalidOperationException("Progress cannot be reset.");

        Interlocked.Exchange(ref progress, 0);
        Interlocked.Increment(ref progressStage);
    }

    private async Task<SolverSolution> SearchRaphael()
    {
        if (State.ActionCount > 0)
        {
            OnWarn?.Invoke("Optimal solver not support existing actions; falling back to Stepwise Genetic.");
            return await SearchStepwiseGenetic().ConfigureAwait(false);
        }

        maxProgress = 50000;

        var s = new SimulatorNoRandom() { State = State };
        var pool = RaphaelUtils.ConvertToRawActions(Config.ActionPool.Where(a => a.Base().IsPossible(s)).ToArray());
        var input = new Raphael.SolverInput()
        {
            CP = checked((ushort)State.Input.Stats.CP),
            Durability = checked((ushort)State.Input.Recipe.MaxDurability),
            Progress = checked((ushort)State.Input.Recipe.MaxProgress),
            Quality = checked((ushort)(State.Input.Recipe.MaxQuality - State.Input.StartingQuality)),
            BaseProgressGain = checked((ushort)State.Input.BaseProgressGain),
            BaseQualityGain = checked((ushort)State.Input.BaseQualityGain),
            JobLevel = checked((byte)State.Input.Stats.Level),
        };

        SimulationState ExecuteActions(IEnumerable<ActionType> actions)
        {
            var sim = new SimulatorNoRandom();
            var (resp, outState, failedIdx) = sim.ExecuteMultiple(State, actions);
            if (resp != ActionResponse.SimulationComplete)
            {
                if (failedIdx != -1)
                    throw new ArgumentException($"Invalid state; simulation failed to execute solution: {string.Join(',', actions)}", nameof(actions));
            }
            return outState;
        }

        ActionType[]? solution = null;

        void OnFinish(Raphael.Action[] s) =>
            solution = RaphaelUtils.ConvertRawActions(s);

        void OnSuggestSolution(Raphael.Action[] s)
        {
            var steps = RaphaelUtils.ConvertRawActions(s);
            var outState = ExecuteActions(steps);
            this.OnSuggestSolution?.Invoke(new(steps, in outState));
        }

        void OnProgress(nuint p)
        {
            var prog = checked((int)p);
            var stage = prog / maxProgress;
            while (stage != progressStage)
                ResetProgress();
            progress = prog % maxProgress;
        }

        void Log(string s) =>
            OnLog?.Invoke(s);

        Raphael.SolverConfig config = new()
        {
            Adversarial = Config.Adversarial,
            BackloadProgress = Config.BackloadProgress,
            LogLevel = Raphael.LevelFilter.Debug,
            ThreadCount = (ushort)Config.MaxThreadCount,
        };

        using var solver = new Raphael.Solver(in config, in input, pool);

        solver.OnFinish += OnFinish;
        solver.OnSuggestSolution += OnSuggestSolution;
        solver.OnProgress += OnProgress;
        solver.OnLog += Log;

        progressStage = 0;
        progress = 0;
        await using var registration = Token.Register(solver.Cancel).ConfigureAwait(true);
        await Task.Run(solver.Solve, Token).ConfigureAwait(true);
        Token.ThrowIfCancellationRequested();

        if (solution == null)
            return new([], State);

        foreach (var action in solution)
            InvokeNewAction(action);

        var outState = ExecuteActions(solution);
        return new(solution, in outState);
    }

    private async Task<SolverSolution> SearchStepwiseGenetic()
    {
        var iterCount = Config.Iterations / Config.ForkCount;
        var maxIterCount = Math.Max(Config.Iterations, Config.MaxIterations) / Config.ForkCount;
        maxProgress = iterCount * Config.ForkCount;

        var definiteActionCount = 0;
        var bestSims = new List<(float Score, SolverSolution Result)>();

        var state = State;
        var sim = new Simulator(Config.ActionPool, Config.MaxStepCount);

        var activeStates = new List<SolverSolution>() { new(Array.Empty<ActionType>(), state) };

        while (activeStates.Count != 0)
        {
            Token.ThrowIfCancellationRequested();

            using var semaphore = new SemaphoreSlim(0, Config.MaxThreadCount);
            var s = Stopwatch.StartNew();
            var tasks = new Task<(float MaxScore, int FurcatedActionIdx, SolverSolution Solution)>[Config.ForkCount];
            for (var i = 0; i < Config.ForkCount; i++)
            {
                var stateIdx = (int)((float)i / Config.ForkCount * activeStates.Count);
                tasks[i] = Task.Run(async () =>
                    {
                        var solver = new MCTS(MCTSConfig, activeStates[stateIdx].State);
                        await semaphore.WaitAsync(Token).ConfigureAwait(false);
                        try
                        {
                            solver.Search(iterCount, maxIterCount, ref progress, Token);
                        }
                        finally
                        {
                            try
                            {
                                semaphore.Release();
                            }
                            catch (ObjectDisposedException) { }
                        }
                        var solution = solver.Solution();
                        return (solver.MaxScore, stateIdx, solution);
                    }, Token);
            }
            semaphore.Release(Config.MaxThreadCount);
            await Task.WhenAll(tasks).WaitAsync(Token).ConfigureAwait(false);
            s.Stop();
            OnLog?.Invoke($"{s.Elapsed.TotalMilliseconds:0.00}ms {(float)progress / Config.ForkCount / s.Elapsed.TotalSeconds / 1000:0.00} kI/s/t");

            Token.ThrowIfCancellationRequested();

            var bestActions = tasks.Select(t => t.Result).OrderByDescending(r => r.MaxScore).Take(Config.FurcatedActionCount).ToArray();

            var newStates = new List<SolverSolution>(Config.FurcatedActionCount);
            for (var i = 0; i < bestActions.Length; ++i)
            {
                var (maxScore, furcatedActionIdx, (solutionActions, _)) = bestActions[i];
                if (solutionActions.Count == 0)
                    continue;

                var (activeActions, activeState) = activeStates[furcatedActionIdx];

                var chosenAction = solutionActions[0];

                var newActions = new List<ActionType>(activeActions) { chosenAction };
                var newState = sim.Execute(activeState, chosenAction).NewState;
                if (sim.IsComplete)
                    bestSims.Add((maxScore, new(newActions, newState)));
                else
                    newStates.Add(new(newActions, newState));
            }

            if (bestSims.Count == 0 && newStates.Count != 0)
            {
                var definiteCount = definiteActionCount;
                var equalCount = int.MaxValue;
                var refActions = newStates[0].Actions;
                for (var i = 1; i < newStates.Count; ++i)
                {
                    var cmpActions = newStates[i].Actions;
                    var possibleCount = Math.Min(Math.Min(refActions.Count, cmpActions.Count), equalCount);
                    var completelyEqual = true;
                    for (var j = definiteCount; j < possibleCount; ++j)
                    {
                        if (refActions[j] != cmpActions[j])
                        {
                            equalCount = j;
                            completelyEqual = false;
                            break;
                        }
                    }
                    if (completelyEqual)
                        equalCount = possibleCount;
                }
                if (definiteCount != equalCount)
                {
                    foreach (var action in refActions.Take(equalCount).Skip(definiteCount))
                        InvokeNewAction(action);

                    definiteActionCount = equalCount;
                }
            }

            ResetProgress();

            activeStates = newStates;
        }

        if (bestSims.Count == 0)
            return new(Array.Empty<ActionType>(), state);

        var result = bestSims.MaxBy(s => s.Score).Result;
        foreach (var action in result.Actions.Skip(definiteActionCount))
            InvokeNewAction(action);

        return result;
    }

    private async Task<SolverSolution> SearchStepwiseForked()
    {
        var iterCount = Config.Iterations / Config.ForkCount;
        var maxIterCount = Math.Max(Config.Iterations, Config.MaxIterations) / Config.ForkCount;
        maxProgress = iterCount * Config.ForkCount;

        var actions = new List<ActionType>();
        var state = State;
        var sim = new Simulator(Config.ActionPool, Config.MaxStepCount, state);
        while (true)
        {
            Token.ThrowIfCancellationRequested();

            if (sim.IsComplete)
                break;

            using var semaphore = new SemaphoreSlim(0, Config.MaxThreadCount);
            var s = Stopwatch.StartNew();
            var tasks = new Task<(float MaxScore, SolverSolution Solution)>[Config.ForkCount];
            for (var i = 0; i < Config.ForkCount; ++i)
                tasks[i] = Task.Run(async () =>
                {
                    var solver = new MCTS(MCTSConfig, state);
                    await semaphore.WaitAsync(Token).ConfigureAwait(false);
                    try
                    {
                        solver.Search(iterCount, maxIterCount, ref progress, Token);
                    }
                    finally
                    {
                        try
                        {
                            semaphore.Release();
                        }
                        catch (ObjectDisposedException) { }
                    }
                    var solution = solver.Solution();
                    return (solver.MaxScore, solution);
                }, Token);
            semaphore.Release(Config.MaxThreadCount);
            await Task.WhenAll(tasks).WaitAsync(Token).ConfigureAwait(false);
            s.Stop();
            OnLog?.Invoke($"{s.Elapsed.TotalMilliseconds:0.00}ms {(float)progress / Config.ForkCount / s.Elapsed.TotalSeconds / 1000:0.00} kI/s/t");

            Token.ThrowIfCancellationRequested();

            var (maxScore, solution) = tasks.Select(t => t.Result).MaxBy(r => r.MaxScore);

            var chosenAction = solution.Actions[0];
            InvokeNewAction(chosenAction);

            (_, state) = sim.Execute(state, chosenAction);
            actions.Add(chosenAction);

            ResetProgress();
        }

        return new(actions, state);
    }

    private Task<SolverSolution> SearchStepwise()
    {
        maxProgress = Config.Iterations;

        var actions = new List<ActionType>();
        var state = State;
        var sim = new Simulator(Config.ActionPool, Config.MaxStepCount, state);
        while (true)
        {
            Token.ThrowIfCancellationRequested();

            if (sim.IsComplete)
                break;

            var solver = new MCTS(MCTSConfig, state);

            var s = Stopwatch.StartNew();
            solver.Search(Config.Iterations, Config.MaxIterations, ref progress, Token);
            s.Stop();
            OnLog?.Invoke($"{s.Elapsed.TotalMilliseconds:0.00}ms {progress / s.Elapsed.TotalSeconds / 1000:0.00} kI/s");

            var solution = solver.Solution();

            var chosenAction = solution.Actions[0];
            InvokeNewAction(chosenAction);

            (_, state) = sim.Execute(state, chosenAction);
            actions.Add(chosenAction);

            ResetProgress();
        }

        return Task.FromResult(new SolverSolution(actions, state));
    }

    private async Task<SolverSolution> SearchOneshotForked()
    {
        var iterCount = Config.Iterations / Config.ForkCount;
        var maxIterCount = Math.Max(Config.Iterations, Config.MaxIterations) / Config.ForkCount;
        maxProgress = iterCount * Config.ForkCount;

        using var semaphore = new SemaphoreSlim(0, Config.MaxThreadCount);
        var s = Stopwatch.StartNew();
        var tasks = new Task<(float MaxScore, SolverSolution Solution)>[Config.ForkCount];
        for (var i = 0; i < Config.ForkCount; ++i)
            tasks[i] = Task.Run(async () =>
            {
                var solver = new MCTS(MCTSConfig, State);
                await semaphore.WaitAsync(Token).ConfigureAwait(false);
                try
                {
                    solver.Search(iterCount, maxIterCount, ref progress, Token);
                }
                finally
                {
                    try
                    {
                        semaphore.Release();
                    }
                    catch (ObjectDisposedException) { }
                }
                var solution = solver.Solution();
                return (solver.MaxScore, solution);
            }, Token);
        semaphore.Release(Config.MaxThreadCount);
        await Task.WhenAll(tasks).WaitAsync(Token).ConfigureAwait(false);
        s.Stop();
        OnLog?.Invoke($"{s.Elapsed.TotalMilliseconds:0.00}ms {(float)progress / Config.ForkCount / s.Elapsed.TotalSeconds / 1000:0.00} kI/s/t");

        var solution = tasks.Select(t => t.Result).MaxBy(r => r.MaxScore).Solution;
        foreach (var action in solution.Actions)
            InvokeNewAction(action);

        return solution;
    }

    private Task<SolverSolution> SearchOneshot()
    {
        maxProgress = Config.Iterations;

        var solver = new MCTS(MCTSConfig, State);

        var s = Stopwatch.StartNew();
        solver.Search(Config.Iterations, Config.MaxIterations, ref progress, Token);
        s.Stop();
        OnLog?.Invoke($"{s.Elapsed.TotalMilliseconds:0.00}ms {progress / s.Elapsed.TotalSeconds / 1000:0.00} kI/s");

        var solution = solver.Solution();
        foreach (var action in solution.Actions)
            InvokeNewAction(action);

        return Task.FromResult(solution);
    }

    // Output order of the 35-action MaskablePPO actor.
    private static readonly ActionType[] PpoActions = new[]
    {
        // — openers —
        ActionType.Reflect,
        ActionType.MuscleMemory,
        ActionType.TrainedEye,
        // — synthesis —
        ActionType.BasicSynthesis,
        ActionType.CarefulSynthesis,
        ActionType.Groundwork,
        ActionType.RapidSynthesis,
        ActionType.IntensiveSynthesis,
        ActionType.PrudentSynthesis,
        // — quality —
        ActionType.BasicTouch,
        ActionType.StandardTouch,
        ActionType.AdvancedTouch,
        ActionType.PreparatoryTouch,
        ActionType.ByregotsBlessing,
        ActionType.PreciseTouch,
        ActionType.PrudentTouch,
        ActionType.HastyTouch,
        ActionType.TrainedFinesse,
        ActionType.RefinedTouch,
        ActionType.TrainedPerfection,
        // — special —
        ActionType.DelicateSynthesis,
        // — utility —
        ActionType.MastersMend,
        ActionType.WasteNot,
        ActionType.WasteNot2,
        ActionType.Manipulation,
        ActionType.Observe,
        ActionType.FinalAppraisal,
        ActionType.TricksOfTheTrade,
        ActionType.ImmaculateMend,
        ActionType.CarefulObservation,
        ActionType.HeartAndSoul,
        ActionType.QuickInnovation,
        // — buffs —
        ActionType.GreatStrides,
        ActionType.Innovation,
        ActionType.Veneration,
    };

    public static ActionType[] Solver_PpoActions => [.. PpoActions];
    internal static ReadOnlySpan<ActionType> PolicyActions => PpoActions;

    private Task<SolverSolution> SearchPPO()
    {
        progressStage = -1;
        var state = State;
        var actions = new List<ActionType>();
        var sim = new SimulatorNoRandom { State = state };
        using var policy = new PpoPolicy(Config, PpoBaseDirectory);
        while (!sim.IsComplete && state.ActionCount < Config.MaxStepCount)
        {
            Token.ThrowIfCancellationRequested();
            if (policy.Predict(state) is not { } action)
            {
                OnWarn?.Invoke("PPO: no available action in the selected pool.");
                break;
            }

            var (response, next) = sim.Execute(state, action);
            if (response != ActionResponse.UsedAction)
                throw new InvalidOperationException($"PPO: {action} rejected ({response}).");
            state = next;
            actions.Add(action);
            InvokeNewAction(action);
            Interlocked.Increment(ref progress);
        }
        return Task.FromResult(new SolverSolution(actions, state));
    }

    // _OBS_BUCKET_BOUNDS côté Python.
    private static readonly float[] OBS_BUCKET_BOUNDS =
    {
        0f, 1f, 2f, 3f, 5f, 8f, 13f, 21f, 40f, 80f, 120f
    };

    internal const int PpoObsSize = 82;

    private static float Clamp01(float v) =>
        v < 0f ? 0f : (v > 1f ? 1f : v);

    private static float Seg(float s, float lo, float hi)
    {
        if (hi <= lo) return 0f;
        return Clamp01((s - lo) / (hi - lo));
    }

    private static int ConditionIndex(Condition cond) => cond switch
    {
        Condition.Normal    => 0,
        Condition.Good      => 1,
        Condition.Excellent => 2,
        Condition.Poor      => 3,
        Condition.Centered  => 4,
        Condition.Sturdy    => 5,
        Condition.Pliant    => 6,
        Condition.Malleable => 7,
        Condition.Primed    => 8,
        Condition.GoodOmen  => 9,
        Condition.Robust    => 10,
        _ => 0
    };

    public static float[] BuildObservation(in SimulationState s)
    {
        var recipe = s.Input.Recipe;
        var stats  = s.Input.Stats;
        var eff    = s.ActiveEffects;

        int requiredQuality = Math.Max(0, recipe.RequiredQuality);

        bool canHq = recipe.HasHqTarget;
        float difficulty = MathF.Max(1f, recipe.MaxProgress);
        float qualityCap = recipe.QualityTarget;
        float maxDur   = MathF.Max(1f, recipe.MaxDurability);
        float maxCp    = MathF.Max(1f, stats.CP);
        float baseProg = MathF.Max(1f, s.Input.BaseProgressGain);
        float baseQual = MathF.Max(1f, s.Input.BaseQualityGain);

        const float lambda = 0.7f; // Training phase_lambda
        float actionsProgNeeded = difficulty / baseProg;
        float actionsQualNeeded = qualityCap / baseQual;
        float aEff = actionsProgNeeded + lambda * actionsQualNeeded;
        int horizon = Math.Max(1, (int)Math.Ceiling(1.5f * MathF.Max(1f, aEff)));

        var obs = new List<float>(PpoObsSize);

        // --- core: 20 buckets + 10 scalaires = 30 valeurs
        float remProg = MathF.Max(0f, difficulty - s.Progress);
        float remQual = MathF.Max(0f, qualityCap - s.Quality);
        float stepsLeftProg = remProg / baseProg;
        float stepsLeftQual = remQual / baseQual;

        for (int i = 0; i < OBS_BUCKET_BOUNDS.Length - 1; i++)
            obs.Add(Seg(stepsLeftProg, OBS_BUCKET_BOUNDS[i], OBS_BUCKET_BOUNDS[i + 1]));
        for (int i = 0; i < OBS_BUCKET_BOUNDS.Length - 1; i++)
            obs.Add(Seg(stepsLeftQual, OBS_BUCKET_BOUNDS[i], OBS_BUCKET_BOUNDS[i + 1]));

        float qualDone = qualityCap > 0f ? Clamp01(s.Quality / qualityCap) : 1f;
        float progDone = difficulty > 0f ? Clamp01(s.Progress / difficulty) : 0f;
        float isQualityMaxed = qualityCap > 0f && s.Quality >= qualityCap ? 1f : 0f;
        float elapsedRatio = Clamp01(s.StepCount / (float)horizon);
        float remainingRatio = Clamp01((horizon - s.StepCount) / (float)horizon);
        int remainingSteps = Math.Max(1, horizon - s.StepCount);
        float durActionsLeftNorm = Clamp01((s.Durability / 10f) / 20f);
        float cpPerRemainingStepNorm = Clamp01((s.CP / (float)remainingSteps) / 100f);

        obs.Add(Clamp01(s.CP / maxCp));
        obs.Add(Clamp01(s.Durability / maxDur));
        obs.Add(Clamp01(eff.InnerQuiet / 10f));
        obs.Add(qualDone);
        obs.Add(progDone);
        obs.Add(isQualityMaxed);
        obs.Add(elapsedRatio);
        obs.Add(remainingRatio);
        obs.Add(durActionsLeftNorm);
        obs.Add(cpPerRemainingStepNorm);

        // --- condition one-hot (11)
        int condition = ConditionIndex(s.Condition);
        for (int i = 0; i < 11; i++)
            obs.Add(i == condition ? 1f : 0f);

        // _BUFF_ORDER, normalized by the usual duration plus two Primed turns.
        obs.Add(Clamp01(eff.MuscleMemory / 7f));
        obs.Add(Clamp01(Math.Max(eff.WasteNot, eff.WasteNot2) / 10f));
        obs.Add(Clamp01(eff.Manipulation / 10f));
        obs.Add(Clamp01(eff.GreatStrides / 5f));
        obs.Add(Clamp01(eff.Innovation / 6f));
        obs.Add(Clamp01(eff.Veneration / 6f));
        obs.Add(Clamp01(eff.FinalAppraisal / 7f));
        obs.Add(Clamp01(eff.Expedience / 3f));

        // --- recipe_scalars (1): max_dur / 100
        obs.Add(Clamp01(recipe.MaxDurability / 100f));

        // --- stats_scalars (2): level / 100, cp_max / 1000
        obs.Add(Clamp01(stats.Level / 100f));
        obs.Add(Clamp01(stats.CP / 1000f));

        // --- splendor_flag (1)
        obs.Add(stats.HasSplendorousBuff ? 1f : 0f);

        // --- combo flags (3): Standard Touch, Advanced Touch, Refined Touch
        float stdCombo = s.ActionStates.Combo == ActionProc.UsedBasicTouch ? 1f : 0f;
        float advCombo = s.ActionStates.Combo == ActionProc.AdvancedTouch  ? 1f : 0f;
        float refCombo = stdCombo;
        obs.Add(stdCombo);
        obs.Add(advCombo);
        obs.Add(refCombo);

        // --- specialist_usages (3): Careful Observation / Heart and Soul / Quick Innovation
        obs.Add(Clamp01(s.ActionStates.CarefulObservationCount / 3f));
        obs.Add(s.ActionStates.UsedHeartAndSoul    ? 1f : 0f);
        obs.Add(s.ActionStates.UsedQuickInnovation ? 1f : 0f);

        // --- flags (3): heart_and_soul_active, trained_perfection_used, trained_perfection_pending
        obs.Add(eff.HeartAndSoul ? 1f : 0f);
        obs.Add(s.ActionStates.UsedTrainedPerfection ? 1f : 0f);
        obs.Add(eff.TrainedPerfection ? 1f : 0f);

        // --- togo (1): budget_ratio = min(1, step_count / (A_eff + 1))
        obs.Add(Clamp01(s.StepCount / (MathF.Max(1f, aEff) + 1f)));

        // --- rq_vec (1): break_if_not_max
        float breakIfNotMax = requiredQuality > 0 && !canHq ? 1f : 0f;
        obs.Add(breakIfNotMax);

        // --- cond_flag_vec (11), même bit order: 1 << i
        int condFlag = recipe.ConditionsFlag;
        for (int i = 0; i < 11; i++)
            obs.Add(((condFlag & (1 << i)) != 0) ? 1f : 0f);

        // --- extra (7): can_hq, required_quality_ratio, A_p/A_q, craft/control, specialist
        float requiredQualityRatio = qualityCap > 0f ? requiredQuality / qualityCap : 0f;
        obs.Add(canHq ? 1f : 0f);
        obs.Add(Clamp01(requiredQualityRatio));
        obs.Add(Clamp01(actionsProgNeeded / 50f));
        obs.Add(Clamp01(actionsQualNeeded / 50f));
        obs.Add(Clamp01(stats.Craftsmanship / 10000f));
        obs.Add(Clamp01(stats.Control / 10000f));
        obs.Add(stats.IsSpecialist ? 1f : 0f);

        if (obs.Count != PpoObsSize)
            throw new InvalidOperationException($"PPO obs builder bug: expected {PpoObsSize}, got {obs.Count}");

        return obs.ToArray();
    }
}
