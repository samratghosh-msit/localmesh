Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = root
pythonw = root & "\.venv\Scripts\pythonw.exe"
If fso.FileExists(pythonw) Then
    shell.Run """" & pythonw & """ -m backend.main", 0, False
Else
    shell.Run """" & root & "\run.bat""", 1, False
End If
