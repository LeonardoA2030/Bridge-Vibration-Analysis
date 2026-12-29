#define AppVersion "2.8.11"

[Setup]
AppId={{F5677CCD-57F7-40A5-A03E-0A2B8837C7E8}
AppName=Bridge Vibration Analysis
AppVersion={#AppVersion}
AppPublisher=Bridge Vibration Analysis Contributors
DefaultDirName={localappdata}\Programs\Bridge Vibration Analysis
DefaultGroupName=Bridge Vibration Analysis
DisableProgramGroupPage=yes
DisableDirPage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=Bridge_Vibration_Analysis_{#AppVersion}_Setup
SetupIconFile=..\src\assets\bridge.ico
UninstallDisplayIcon={app}\BridgeVibrationAnalysis.exe
Compression=lzma2/fast
SolidCompression=yes
LZMANumBlockThreads=2
LZMADictionarySize=16384
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
Uninstallable=yes
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "dist\BridgeVibrationAnalysis\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{userdesktop}\Bridge Vibration Analysis"; Filename: "{app}\BridgeVibrationAnalysis.exe"; WorkingDir: "{app}"; Tasks: desktopicon
Name: "{userprograms}\Bridge Vibration Analysis"; Filename: "{app}\BridgeVibrationAnalysis.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\BridgeVibrationAnalysis.exe"; Description: "Launch Bridge Vibration Analysis"; Flags: nowait postinstall skipifsilent
