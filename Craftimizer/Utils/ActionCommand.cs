using Craftimizer.Simulator.Actions;
using System;

namespace Craftimizer.Utils;

internal static class ActionCommand
{
    internal static string Format(ActionType action, Func<ActionType, string> localizedName, bool includeWait = false)
    {
        var data = action.Base();
        if (data is BaseComboAction)
            throw new ArgumentException("Combo actions are not supported", nameof(action));

        // Expedience upgrades the Hasty Touch button. /ac still uses its base name.
        // Keep Daring Touch for the displayed action, legality checks and simulation.
        var button = action == ActionType.DaringTouch ? ActionType.HastyTouch : action;
        var command = $"/ac \"{localizedName(button)}\"";
        return includeWait ? $"{command} <wait.{data.MacroWaitTime}>" : command;
    }
}
