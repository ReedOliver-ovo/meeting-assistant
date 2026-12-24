using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

[assembly: AssemblyTitle("Meeting Assistant")]
[assembly: AssemblyProduct("Meeting Assistant")]
[assembly: AssemblyDescription("Windows 会议录制、多模态转写与智能纪要助手")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class Program
{
    private const uint MbOk = 0x00000000;
    private const uint MbIconError = 0x00000010;

    [DllImport("user32.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int MessageBoxW(IntPtr hWnd, string text, string caption, uint type);

    private static void ShowError(string message)
    {
        MessageBoxW(IntPtr.Zero, message, "Meeting Assistant", MbOk | MbIconError);
    }

    private static string QuoteArg(string arg)
    {
        if (string.IsNullOrEmpty(arg)) return "\"\"";
        if (arg.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) < 0) return arg;
        var sb = new StringBuilder("\"");
        int backslashes = 0;
        foreach (char c in arg)
        {
            if (c == '\\') { backslashes++; }
            else if (c == '"') { sb.Append('\\', backslashes * 2 + 1).Append('"'); backslashes = 0; }
            else { sb.Append('\\', backslashes).Append(c); backslashes = 0; }
        }
        return sb.Append('\\', backslashes * 2).Append('"').ToString();
    }

    [STAThread]
    private static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string pythonw = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
        if (!File.Exists(pythonw))
        {
            ShowError("Virtual environment interpreter not found:\n" + pythonw);
            return 1;
        }

        var arguments = new StringBuilder("-m meeting_assistant.cli tray");
        if (args != null)
        {
            foreach (string arg in args)
                arguments.Append(' ').Append(QuoteArg(arg));
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = pythonw,
                Arguments = arguments.ToString(),
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            Process.Start(psi);
            return 0;
        }
        catch (Exception ex)
        {
            ShowError("Failed to launch Meeting Assistant:\n" + ex.Message);
            return 1;
        }
    }
}
