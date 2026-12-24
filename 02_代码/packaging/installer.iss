; FrictionLab AI Windows 安装包脚本（Inno Setup 6）
; 编译：python packaging/build_installer.py  或  ISCC.exe packaging/installer.iss

#define MyAppName "FrictionLab AI"
#define MyAppVersion "2.2.0"
#define MyAppPublisher "FrictionLab AI Project Team"
#define MyAppURL "https://github.com/Tangseng525/frictionlab-ai"
#define MyAppExeName "FrictionLabAI.exe"

[Setup]
AppId={{8F2A5C1E-4B7D-4E9A-A1C3-5D6E7F8A9B0C}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
AppCopyright=GPL-3.0-or-later · FrictionLab AI Project Team
DefaultDirName={autopf}\FrictionLab AI
DefaultGroupName=FrictionLab AI
DisableProgramGroupPage=no
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir=..\dist\installer
OutputBaseFilename=FrictionLabAI_Setup_v{#MyAppVersion}
SetupIconFile=..\assets\icons\logo.ico
WizardStyle=modern
WizardImageFile=wizard.bmp
WizardSmallImageFile=wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
UninstallDisplayName={#MyAppName} {#MyAppVersion}
UninstallDisplayIcon={app}\{#MyAppExeName}
VersionInfoVersion=2.2.0.0
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription={#MyAppName} Windows Installer
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion=2.2.0.0
LicenseFile=..\..\LICENSE
SetupLogging=yes
CloseApplications=yes
RestartApplications=no
UsePreviousAppDir=yes
UsePreviousTasks=yes
DirExistsWarning=auto
ShowLanguageDialog=no

[Languages]
Name: "chinesesimp"; MessagesFile: "ChineseSimplified.isl"

[Messages]
chinesesimp.WelcomeLabel2=本程序将在您的计算机上安装 [name/ver]。%n%nFrictionLab AI 是面向冰-金属摩擦实验的多通道力传感智能读数与质量评估桌面工作台：内置物理先验集成模型、PGAP-Net 稳态注意力、CSV 实时 3D 运动重建与批量分析，完全本地运行，无需安装 Python。%n%n点击“下一步”继续，或点击“取消”退出安装程序。
chinesesimp.FinishedLabel=FrictionLab AI 已安装完成。%n%n安装程序已创建开始菜单快捷方式，并在您勾选时创建桌面快捷方式。首次启动会显示三步使用引导。%n%n点击“完成”退出安装程序，或勾选下方选项立即启动 FrictionLab AI。

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式(&D)"; GroupDescription: "附加任务："; Flags: checkedonce

[Files]
Source: "..\dist\FrictionLabAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\FrictionLab AI\FrictionLab AI"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Comment: "冰-金属摩擦系数智能预测与质量评估工作台"
Name: "{autoprograms}\FrictionLab AI\卸载 FrictionLab AI"; Filename: "{uninstallexe}"; Comment: "卸载 FrictionLab AI"
Name: "{autodesktop}\FrictionLab AI"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#MyAppExeName}"; Comment: "冰-金属摩擦系数智能预测与质量评估工作台"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "立即启动 FrictionLab AI"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
