// .NET Framework 4 /target:winexe。编译与部署参见 启动器编译.md。
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("漫画校正")]
[assembly: AssemblyDescription("漫画页面朝向校正桌面启动器")]

internal static class Launcher
{
    private static string FindPython()
    {
        const string key = @"\SOFTWARE\Python\PythonCore\3.13\InstallPath";
        foreach (string hive in new[] { "HKEY_CURRENT_USER", "HKEY_LOCAL_MACHINE" })
        {
            string path = Registry.GetValue(hive + key, "WindowedExecutablePath", null) as string;
            if (!String.IsNullOrEmpty(path) && File.Exists(path))
                return path;
        }
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string standard = Path.Combine(local, @"Programs\Python\Python313\pythonw.exe");
        if (File.Exists(standard))
            return standard;
        throw new FileNotFoundException("找不到 Python 3.13 的 pythonw.exe，请安装含 Tcl/Tk 的 Windows 版 Python 3.13。");
    }

    // 为 Windows 参数中的双引号及引号前的反斜线转义，包括目录末尾的反斜线。
    private static string Quote(string value)
    {
        StringBuilder result = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in value)
        {
            if (c == '\\')
            {
                slashes++;
                continue;
            }
            result.Append('\\', c == '"' ? 2 * slashes + 1 : slashes);
            result.Append(c);
            slashes = 0;
        }
        return result.Append('\\', 2 * slashes).Append('"').ToString();
    }

    [STAThread]
    private static int Main(string[] args)
    {
        bool test = args.Length == 1 && args[0] == "--self-test";
        try
        {
            string folder = AppDomain.CurrentDomain.BaseDirectory;
            string script = Path.Combine(folder, "desktop.py");
            if (!File.Exists(script))
            {
                folder = @"Y:\漫画校正";
                script = Path.Combine(folder, "desktop.py");
            }
            if (!File.Exists(script))
                throw new FileNotFoundException("找不到桌面程序，请确认文件存在并且可以读取。\n" + script);

            string command = "-B -X utf8 " + Quote(script);
            foreach (string arg in args)
                command += " " + Quote(arg);
            ProcessStartInfo info = new ProcessStartInfo(FindPython(), command) {
                WorkingDirectory = folder,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using (Process child = Process.Start(info))
            {
                child.WaitForExit();
                int code = child.ExitCode;
                if (!test && code != 0)
                    MessageBox.Show("桌面程序异常退出，退出代码为 " + code +
                        "。请在程序目录运行 py -3.13 -X utf8 desktop.py 查看详情。",
                        "漫画校正", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return code;
            }
        }
        catch (Exception error)
        {
            if (!test)
                MessageBox.Show(error.Message, "无法启动漫画校正", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
