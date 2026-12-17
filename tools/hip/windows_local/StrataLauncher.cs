using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

namespace Strata
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
                string pythonw = Path.Combine(baseDir, @"runtime\python\pythonw.exe");

                if (!File.Exists(pythonw))
                {
                    MessageBox.Show(
                        "找不到运行环境：\r\n" + pythonw + "\r\n\r\n请确认 Strata 已完整解压。",
                        "Strata RDNA3",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error);
                    return 1;
                }

                string quotedArgs = "";
                foreach (string a in args)
                {
                    if (quotedArgs.Length > 0) quotedArgs += " ";
                    quotedArgs += QuoteArgument(a);
                }

                string arguments = "-B -X utf8 manager.py";
                if (quotedArgs.Length > 0) arguments += " " + quotedArgs;

                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = pythonw;
                psi.Arguments = arguments;
                psi.WorkingDirectory = baseDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                Process.Start(psi);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动 Strata 失败：\r\n" + ex.Message,
                    "Strata RDNA3",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return 1;
            }
        }

        private static string QuoteArgument(string arg)
        {
            if (arg == null) return "\"\"";
            if (arg.Length > 0 && arg.IndexOfAny(new char[] { ' ', '\t', '\n', '\v', '"' }) < 0)
                return arg;
            System.Text.StringBuilder sb = new System.Text.StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\')
                {
                    backslashes++;
                }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(c);
                }
            }
            if (backslashes > 0) sb.Append('\\', backslashes * 2);
            sb.Append('"');
            return sb.ToString();
        }
    }
}
