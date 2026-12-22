Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwExe = baseDir & "\.venv\Scripts\pythonw.exe"

If Not fso.FileExists(pythonwExe) Then
    MsgBox "Virtual environment interpreter not found:" & vbCrLf & pythonwExe, vbCritical, "Meeting Assistant"
    WScript.Quit 1
End If

shell.CurrentDirectory = baseDir
cmd = """" & pythonwExe & """ -m meeting_assistant.cli tray"
shell.Run cmd, 0, False
