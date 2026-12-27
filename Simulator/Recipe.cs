namespace Craftimizer.Simulator;

public sealed record RecipeInfo
{
    public bool? CanHq { get; init; }
    public bool HasHqTarget => CanHq ?? (RequiredQuality == 0 && MaxQuality > 0);
    // Expert collectables can have a quality gauge without a minimum or HQ flag.
    public int QualityTarget => HasHqTarget || RequiredQuality == 0 ? MaxQuality : RequiredQuality;
    public bool IsExpert { get; init; }
    public int ClassJobLevel { get; init; }
    public ushort ConditionsFlag { get; init; }
    public int MaxDurability { get; init; }
    public int MaxQuality { get; init; }
    public int MaxProgress { get; init; }

    public int QualityModifier { get; init; }
    public int QualityDivider { get; init; }
    public int ProgressModifier { get; init; }
    public int ProgressDivider { get; init; }

	public int RequiredQuality { get; init; }
}
