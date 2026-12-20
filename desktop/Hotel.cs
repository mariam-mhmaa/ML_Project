using System;
using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;
using System.IO;
using System.Threading.Tasks;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Web.WebView2.Core;

class Hotel : Form {
    readonly string root=AppDomain.CurrentDomain.BaseDirectory;
    readonly string profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"City Hotel");
    Process server;
    readonly bool verify;
    readonly WebView2 view=new WebView2();
    readonly Label splash=new Label();
    string errors="";
    [STAThread] static void Main(string[] args){
        Application.EnableVisualStyles();
        using(var window=new Hotel(args.Length==1 && args[0]=="--verify")) Application.Run(window);
    }
    Hotel(bool check){
        verify=check;
        Text="City Hotel";
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        StartPosition=FormStartPosition.CenterScreen;
        Size=new Size(1280,850);
        MinimumSize=new Size(440,480);
        BackColor=Color.FromArgb(250,247,242);
        splash.Dock=DockStyle.Fill;
        splash.ForeColor=Color.FromArgb(58,33,25);
        splash.TextAlign=ContentAlignment.MiddleCenter;
        splash.Font=new Font("Georgia",19);
        splash.Text="City Hotel\r\n\r\nPreparing your stay…";
        view.Dock=DockStyle.Fill;
        Controls.Add(view);
        Controls.Add(splash);
        splash.BringToFront();
        Shown+=Start;
        FormClosed+=delegate {if(server!=null && !server.HasExited)server.Kill();};
    }
    async void Start(object sender,EventArgs args){
        try {
            Directory.CreateDirectory(profile);
            var start=new ProcessStartInfo(Path.Combine(root,@"runtime\python.exe"),"-I -B server.py"){
                WorkingDirectory=Path.Combine(root,@"runtime\hotel"),UseShellExecute=false,CreateNoWindow=true,
                RedirectStandardOutput=true,RedirectStandardError=true
            };
            start.EnvironmentVariables["MPLCONFIGDIR"]=Path.Combine(profile,"plots");
            server=Process.Start(start);
            server.ErrorDataReceived+=(s,e)=>{if(e.Data!=null)errors+=e.Data+Environment.NewLine;};
            server.BeginErrorReadLine();
            var portTask=server.StandardOutput.ReadLineAsync();
            var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(profile,"Browser"));
            if(IsDisposed)return;
            await view.EnsureCoreWebView2Async(env);
            if(await Task.WhenAny(portTask,Task.Delay(120000))!=portTask)throw new Exception("Startup timed out.");
            int port;
            if(!int.TryParse(await portTask,out port))throw new Exception("Could not load the local server.");
            var url="http://127.0.0.1:"+port+"/";
            var core=view.CoreWebView2;
            core.NewWindowRequested+=(s,e)=>{
                e.Handled=true;
                if(e.Uri.StartsWith(url,StringComparison.Ordinal))core.Navigate(e.Uri);
            };
            core.NavigationStarting+=(s,e)=>{if(!e.Uri.StartsWith(url,StringComparison.Ordinal))e.Cancel=true;};
            core.NavigationCompleted+=delegate {splash.Hide();};
            var back=new Button{Text="Back to City Hotel",Dock=DockStyle.Top,Height=36,Visible=false};
            back.Click+=delegate {core.GoBack();};
            Controls.Add(back);
            core.SourceChanged+=delegate {back.Visible=core.Source.StartsWith(url+"outputs/");};
            core.Navigate(url+(verify?"#booking":""));
            if(verify){
                for(int i=0;i<180;i++){
                    await Task.Delay(500);
                    var result=await core.ExecuteScriptAsync(@"(()=>{const b=document.querySelector('button[type=submit]');
                    if(!b||b.disabled)return '';
                    if(!window.sent){document.querySelector('#example').click();b.click();window.sent=true;return ''}
                    return document.querySelector('#prediction summary')?document.querySelector('#prediction').textContent:''})()");
                    if(result.Contains("115.88") && result.Contains("GMM")){
                        File.WriteAllText(Path.Combine(root,"runtime","verification.txt"),result);
                        Close();return;
                    }
                }
                throw new Exception("Booking verification timed out.");
            }
        }catch(Exception ex){
            if(IsDisposed)return;
            if(verify)File.WriteAllText(Path.Combine(root,"runtime","verification.txt"),ex.ToString()+errors);
            else MessageBox.Show(ex.Message+"\n"+errors,"City Hotel");
            Close();
        }
    }
}
