param([string]$Name, [string]$Script, [string]$Log)
$root = "D:\MainProject\MajorProject"
$cmd = "/c cd /d $root\nexus-ai-engine && $root\nexus-web-portal\backend\.venv\Scripts\python.exe -u $Script > $root\_training\$Log 2>&1 && echo RUN_FINISHED_OK >> $root\_training\$Log || echo RUN_FAILED >> $root\_training\$Log"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $cmd
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0
Register-ScheduledTask -TaskName $Name -Action $action -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $Name
"started $Name"
