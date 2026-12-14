namespace PulSAR.Core.Extensions;

using System;

public static class ConsoleExtensions
{
    public static TextOutputId controlDebugId = TextOutputId.INFO;

    extension(Console)
    {
        public static void WriteOutput(String text, TextOutputId debugId = TextOutputId.NORMAL)
        {
            switch (debugId)
            {
                case TextOutputId.INFO:
                    if (controlDebugId == TextOutputId.INFO)
                        System.Console.WriteLine($"[INFO] {text}");
                    break;
                case TextOutputId.WARNING:
                    if (controlDebugId == TextOutputId.WARNING)
                        System.Console.WriteLine($"[WARN] {text}");
                    break;
                case TextOutputId.ERROR:
                    if (controlDebugId == TextOutputId.ERROR)
                        System.Console.WriteLine($"[ERROR] {text}");
                    break;
                case TextOutputId.VERBOSE:
                    if (controlDebugId == TextOutputId.VERBOSE)
                        System.Console.WriteLine($"[VERBOSE] {text}");
                    break;
                default:
                    System.Console.WriteLine($"{text}");
                    break;
            }
        }
    }
}