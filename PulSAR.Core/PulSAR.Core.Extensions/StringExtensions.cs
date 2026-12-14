namespace PulSAR.Core.Extensions;

public static class StringExtensions
{
    public static string CleanText(this String text)
    {
        return text.Replace('\r', ' ').Replace('\n', ' ').Replace('\t', ' ');
    }
}