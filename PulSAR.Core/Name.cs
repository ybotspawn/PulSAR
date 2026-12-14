namespace PulSAR.Core;

public class Name
{
    public Word? Title {get; set;}
    public List<Word> properNames {get; set;}

    public String ProperNameString()
    {
        string fullName = "";
        foreach (var w in properNames)
        {
            if (w.wordBuilder.ToString().Equals("'"))
            {
                fullName = fullName.Trim();
                fullName = $"{fullName}{w.wordBuilder.ToString()}";
            }
            else
                fullName = $"{fullName}{w.wordBuilder.ToString()} ";
        }

        return fullName.Trim();
    }
    public int? StartIndex => properNames.FirstOrDefault()?.startIndex;
    public int? EndIndex => properNames.LastOrDefault()?.endIndex;
}