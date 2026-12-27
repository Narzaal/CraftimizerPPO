using Dalamud.Bindings.ImGui;
using Dalamud.Bindings.ImPlot;
using System;
using System.Numerics;

namespace Craftimizer.Plugin;

public static class ImRaii2
{
    public sealed class EndObject(Action endAction, bool success = true, bool endOnlyOnSuccess = false) : IDisposable
    {
        private bool disposed;

        public bool Success { get; } = success;

        public void Dispose()
        {
            if (disposed)
                return;

            if (!endOnlyOnSuccess || Success)
                endAction();

            disposed = true;
        }

        public static bool operator true(EndObject i) => i.Success;
        public static bool operator false(EndObject i) => !i.Success;
        public static bool operator !(EndObject i) => !i.Success;
        public static bool operator &(EndObject i, bool value) => i.Success && value;
        public static bool operator |(EndObject i, bool value) => i.Success || value;
    }

    public static EndObject GroupPanel(string name, float width, out float internalWidth)
    {
        internalWidth = ImGuiUtils.BeginGroupPanel(name, width);
        return new EndObject(ImGuiUtils.EndGroupPanel);
    }

    public static EndObject Plot(string titleId, Vector2 size, ImPlotFlags flags)
    {
        return new EndObject(ImPlot.EndPlot, ImPlot.BeginPlot(titleId, size, flags), endOnlyOnSuccess: true);
    }

    public static EndObject PushStyle(ImPlotStyleVar idx, Vector2 val)
    {
        ImPlot.PushStyleVar(idx, val);
        return new EndObject(() => ImPlot.PopStyleVar());
    }

    public static EndObject PushStyle(ImPlotStyleVar idx, float val)
    {
        ImPlot.PushStyleVar(idx, val);
        return new EndObject(() => ImPlot.PopStyleVar());
    }

    public static EndObject PushColor(ImPlotCol idx, Vector4 col)
    {
        ImPlot.PushStyleColor(idx, col);
        return new EndObject(() => ImPlot.PopStyleColor());
    }

    public static EndObject TextWrapPos(float wrapLocalPosX)
    {
        ImGui.PushTextWrapPos(wrapLocalPosX);
        return new EndObject(ImGui.PopTextWrapPos);
    }
}