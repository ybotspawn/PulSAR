namespace PulSAR.Core.Extensions;

using System;

public static class ConsoleExtensions
{
    public static DebugId controlDebugId = DebugId.INFO;

    extension(Console)
    {
        public static void WriteDebugLine(String text, DebugId debugId = DebugId.INFO)
        {
            switch (debugId)
            {
                case DebugId.INFO:
                    if (controlDebugId == DebugId.INFO)
                        System.Console.WriteLine($"[INFO] {text}");
                    break;
                case DebugId.WARNING:
                    if (controlDebugId == DebugId.WARNING)
                        System.Console.WriteLine($"[WARN] {text}");
                    break;
                case DebugId.ERROR:
                    if (controlDebugId == DebugId.ERROR)
                        System.Console.WriteLine($"[ERROR] {text}");
                    break;
                case DebugId.VERBOSE:
                    if (controlDebugId == DebugId.VERBOSE)
                        System.Console.WriteLine($"[VERBOSE] {text}");
                    break;
                default:
                    break;
            }
        }
    }
}