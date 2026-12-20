# Fyodor Companion. The only transport is the child agent's UTF-8 JSON lines.
[CmdletBinding()]
param(
    [string]$Workspace,
    [string]$Model,
    [string]$Endpoint,
    [string]$Provider,
    [string]$Protocol,
    [string]$KeyEnv,
    [switch]$CheckUI
)

$ErrorActionPreference = 'Stop'
if ([Threading.Thread]::CurrentThread.ApartmentState -ne 'STA') {
    throw 'Start Fyodor Companion with PowerShell -STA.'
}
Add-Type -AssemblyName PresentationFramework, PresentationCore, WindowsBase

[xml]$layout = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
 xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
 Title="Fyodor Companion" Width="436" Height="612" MinWidth="390" MinHeight="500"
 WindowStyle="None" ResizeMode="CanResizeWithGrip" Topmost="True"
 Background="#0E1724" Foreground="#E1EDFC" FontFamily="Segoe UI" FontSize="14"
 UseLayoutRounding="True" TextOptions.TextFormattingMode="Display">
  <WindowChrome.WindowChrome>
    <WindowChrome ResizeBorderThickness="5" CaptionHeight="0" GlassFrameThickness="0" CornerRadius="10"/>
  </WindowChrome.WindowChrome>
  <Window.Resources>
    <Style TargetType="Button">
      <Setter Property="Foreground" Value="#E1EDFC"/>
      <Setter Property="Background" Value="#1F324A"/>
      <Setter Property="BorderBrush" Value="#2D4663"/>
      <Setter Property="Padding" Value="11,7"/>
      <Setter Property="MinHeight" Value="31"/>
      <Setter Property="Cursor" Value="Hand"/>
      <Setter Property="FontWeight" Value="SemiBold"/>
      <Setter Property="FontSize" Value="13"/>
      <Setter Property="Template">
        <Setter.Value>
          <ControlTemplate TargetType="Button">
            <Border x:Name="Shell" Background="{TemplateBinding Background}" CornerRadius="7"
             BorderBrush="{TemplateBinding BorderBrush}" BorderThickness="1" Padding="{TemplateBinding Padding}">
              <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
            </Border>
            <ControlTemplate.Triggers>
              <Trigger Property="IsMouseOver" Value="True"><Setter TargetName="Shell" Property="BorderBrush" Value="#C5E6FF"/></Trigger>
              <Trigger Property="IsKeyboardFocused" Value="True"><Setter TargetName="Shell" Property="BorderBrush" Value="White"/></Trigger>
              <Trigger Property="IsPressed" Value="True"><Setter TargetName="Shell" Property="Opacity" Value="0.75"/></Trigger>
              <Trigger Property="IsEnabled" Value="False"><Setter TargetName="Shell" Property="Opacity" Value="0.4"/></Trigger>
            </ControlTemplate.Triggers>
          </ControlTemplate>
        </Setter.Value>
      </Setter>
    </Style>
    <Style TargetType="TextBox">
      <Setter Property="Background" Value="Transparent"/>
      <Setter Property="BorderThickness" Value="0"/>
      <Setter Property="Foreground" Value="#E1EDFC"/>
      <Setter Property="CaretBrush" Value="#8AC5FF"/>
      <Setter Property="SelectionBrush" Value="#305783"/>
      <Setter Property="TextWrapping" Value="Wrap"/>
      <Setter Property="VerticalScrollBarVisibility" Value="Auto"/>
    </Style>
  </Window.Resources>
  <Border BorderBrush="#3E5778" BorderThickness="1">
    <Grid>
      <Grid.RowDefinitions>
        <RowDefinition Height="Auto"/><RowDefinition Height="Auto"/><RowDefinition/>
        <RowDefinition Height="Auto"/><RowDefinition Height="Auto"/>
      </Grid.RowDefinitions>
      <DockPanel Margin="15,12,12,0">
        <Button x:Name="CloseButton" DockPanel.Dock="Right" FontFamily="Segoe MDL2 Assets" Content="&#xE8BB;"
          Background="Transparent" BorderBrush="Transparent" ToolTip="Close companion" AutomationProperties.Name="Close companion"/>
        <Button x:Name="Minimize" DockPanel.Dock="Right" FontFamily="Segoe MDL2 Assets" Content="&#xE921;"
          Background="Transparent" BorderBrush="Transparent" ToolTip="Minimize" AutomationProperties.Name="Minimize"/>
        <StackPanel x:Name="DragRegion" Orientation="Horizontal" Background="Transparent">
          <Border Background="#21486C" CornerRadius="9" Width="35" Height="35">
            <Viewbox Margin="2">
              <Canvas Width="512" Height="512">
                <Path Fill="#E1EDFC" Data="M93 204C55 160 55 87 94 76C129 66 174 95 192 134L256 110L320 134C338 95 383 66 418 76C457 87 457 160 419 204L459 310L438 299L445 334Q399 387 318 412L256 440L194 412Q113 387 67 334L74 299L53 310Z"/>
                <Path Fill="#102441" Data="M103 170Q62 71 153 131Z M409 170Q450 71 359 131Z M119 225Q178 224 219 263L207 289Q145 286 119 225Z M393 225Q334 224 293 263L305 289Q367 286 393 225Z M219 316L293 316L256 351Z M167 193Q192 161 216 220Z M345 193Q320 161 296 220Z"/>
                <Path Fill="#57D7FF" Data="M150 244Q182 246 208 271Q168 276 150 244Z M362 244Q330 246 304 271Q344 276 362 244Z"/>
                <Path Stroke="#102441" StrokeThickness="16" Data="M105 289Q109 255 131 293 M407 289Q403 255 381 293 M256 339Q236 390 196 368 M256 339Q276 390 316 368"/>
              </Canvas>
            </Viewbox>
          </Border>
          <TextBlock VerticalAlignment="Center" Margin="10,0,0,0" FontSize="19" FontWeight="SemiBold">Fyodor<Run FontWeight="Normal" Foreground="#AFC5DF">&#160;Companion</Run></TextBlock>
        </StackPanel>
      </DockPanel>
      <Border Grid.Row="1" BorderBrush="#263C54" BorderThickness="0,0,0,1" Padding="17,12,16,12">
        <DockPanel>
          <Button x:Name="StopButton" DockPanel.Dock="Right" Foreground="#FFAAA6" Content="Stop" ToolTip="End this assistant session and its child processes"/>
          <Ellipse x:Name="Indicator" DockPanel.Dock="Left" Width="8" Height="8" Margin="0,0,9,0" Fill="#8AC5FF"/>
          <StackPanel Margin="0,0,8,0">
            <TextBlock x:Name="StateText" FontWeight="SemiBold" Text="Starting" TextTrimming="CharacterEllipsis"/>
            <TextBlock x:Name="TargetText" Foreground="#92A8C2" FontSize="12" Text="No target selected" TextTrimming="CharacterEllipsis"/>
          </StackPanel>
        </DockPanel>
      </Border>
      <Grid Grid.Row="2" Margin="13,8,10,6">
        <StackPanel x:Name="Welcome" VerticalAlignment="Center" Margin="13">
          <TextBlock FontWeight="SemiBold" FontSize="22" Text="How can I help?" Margin="0,0,0,7"/>
          <TextBlock Foreground="#AFC5DF" TextWrapping="Wrap" LineHeight="21"
           Text="Write a message or dictate one phrase. To work with an app, choose Target and switch to its window."/>
          <TextBlock Margin="0,10,0,0" FontSize="12" Foreground="#92A8C2" TextWrapping="Wrap" x:Name="Connection"/>
        </StackPanel>
        <RichTextBox x:Name="History" IsReadOnly="True" BorderThickness="0" Background="Transparent" Foreground="#E1EDFC"
         IsDocumentEnabled="False" SelectionBrush="#305783" VerticalScrollBarVisibility="Auto" Visibility="Collapsed"
         AutomationProperties.Name="Conversation"/>
      </Grid>
      <Border x:Name="Review" Grid.Row="3" Visibility="Collapsed" CornerRadius="10" Background="#27251F"
       BorderBrush="#8D7246" BorderThickness="1" Margin="14,0,14,10" Padding="12">
        <StackPanel>
          <TextBlock FontWeight="SemiBold" FontSize="16" Foreground="#FFD49E" Text="Review request"/>
          <TextBox x:Name="Request" FontFamily="Consolas" FontSize="13" MaxHeight="145" IsReadOnly="True" Margin="0,8,0,12"
           AutomationProperties.Name="Request for approval"/>
          <UniformGrid Rows="1">
            <Button x:Name="Decline" Content="Decline" Margin="0,0,4,0" ToolTip="Decline this request (Esc)"/>
            <Button x:Name="Approve" Content="Approve once" Background="#FFD49E" Foreground="#241A10" Margin="4,0,0,0"/>
          </UniformGrid>
        </StackPanel>
      </Border>
      <Border Grid.Row="4" x:Name="Composer" CornerRadius="12" Background="#152234" BorderBrush="#344D6B"
       BorderThickness="1" Margin="14,0,14,15" Padding="10">
        <StackPanel>
          <Grid Margin="1,0,1,10">
            <TextBlock x:Name="Hint" Text="Message Fyodor" Foreground="#92A8C2" Margin="4,4,0,0" IsHitTestVisible="False"/>
            <TextBox x:Name="Entry" MinHeight="48" MaxHeight="110" FontSize="15" Padding="2,3,2,3" AcceptsReturn="True"
             ToolTip="Enter to send. Shift+Enter for a new line." AutomationProperties.Name="Message"/>
          </Grid>
          <DockPanel LastChildFill="False">
            <Button x:Name="SendButton" DockPanel.Dock="Right" Background="#8AC5FF" Foreground="#10243E" Content="Send" Padding="16,7"/>
            <Button x:Name="Voice" Margin="0,0,6,0" ToolTip="Dictate one phrase and review the transcript">
              <StackPanel Orientation="Horizontal"><TextBlock FontFamily="Segoe MDL2 Assets" Text="&#xE720;" VerticalAlignment="Center" Margin="0,0,5,0"/><TextBlock Text="Voice"/></StackPanel>
            </Button>
            <Button x:Name="Target" Margin="0,0,6,0" ToolTip="Switch to the desired window within three seconds">
              <StackPanel Orientation="Horizontal"><TextBlock FontFamily="Segoe MDL2 Assets" Text="&#xE7C9;" VerticalAlignment="Center" Margin="0,0,5,0"/><TextBlock Text="Target"/></StackPanel>
            </Button>
            <Button x:Name="ResetButton" Padding="9,7" FontFamily="Segoe MDL2 Assets" Content="&#xE72C;"
             ToolTip="Clear conversation and target" AutomationProperties.Name="Reset conversation"/>
          </DockPanel>
        </StackPanel>
      </Border>
    </Grid>
  </Border>
</Window>
'@

$reader = [System.Xml.XmlNodeReader]::new($layout)
try { $window = [Windows.Markup.XamlReader]::Load($reader) } finally { $reader.Close() }
$ui = @{}
foreach ($name in 'CloseButton','Minimize','DragRegion','StateText','TargetText','Indicator','Welcome','Connection',
                 'StopButton','History','Review','Request','Approve','Decline','Composer','Hint','Entry','SendButton',
                 'Voice','Target','ResetButton') {
    $ui[$name] = $window.FindName($name)
    if (-not $ui[$name]) { throw "Missing companion control $name" }
}
$workArea = [Windows.SystemParameters]::WorkArea
$window.Height = [Math]::Min($window.Height, $workArea.Height - 36)
$window.Left = [Math]::Max($workArea.Left, $workArea.Right - $window.Width - 20)
$window.Top = [Math]::Max($workArea.Top, $workArea.Bottom - $window.Height - 20)
$ui.History.Document.Blocks.Clear()
$ui.History.Document.PagePadding = [Windows.Thickness]::new(5)
$session = @{ Process=$null; Output=$null; ErrorOutput=$null; Phase='stopped'; Deadline=$null; Selecting=$false }
$utf8 = [Text.UTF8Encoding]::new($false)
$timer = [Windows.Threading.DispatcherTimer]::new()
$timer.Interval = [TimeSpan]::FromMilliseconds(60)

function Set-FyodorPhase([string]$Phase, [string]$Label, [string]$Color = '#8AC5FF') {
    $session.Phase = $Phase
    $session.Deadline = $null
    $ui.StateText.Text = $Label
    $ui.StateText.ToolTip = $Label
    $ui.Indicator.Fill = $Color
    $ui.Composer.IsEnabled = $Phase -eq 'prompt'
    $ui.SendButton.IsEnabled = -not [string]::IsNullOrWhiteSpace($ui.Entry.Text)
    $ui.Review.Visibility = if ($Phase -eq 'confirm') { 'Visible' } else { 'Collapsed' }
    $ui.Composer.Visibility = if ($Phase -eq 'confirm') { 'Collapsed' } else { 'Visible' }
    $ui.StopButton.Content = if ($Phase -eq 'stopped') { 'Restart' } else { 'Stop' }
    $ui.StopButton.ToolTip = if ($Phase -eq 'stopped') { 'Start a new session' } else { 'End this session and its child processes' }
}

function Add-FyodorMessage([string]$Role, [string]$Text, [string]$Color = '#8AC5FF') {
    $ui.Welcome.Visibility = 'Collapsed'
    $ui.History.Visibility = 'Visible'
    $heading = [Windows.Documents.Run]::new($Role + [Environment]::NewLine)
    $heading.FontWeight = [Windows.FontWeights]::SemiBold
    $heading.FontSize = 12
    $heading.Foreground = $Color
    $paragraph = [Windows.Documents.Paragraph]::new($heading)
    $paragraph.Margin = [Windows.Thickness]::new(0, 4, 8, 11)
    $paragraph.LineHeight = 21
    $paragraph.Inlines.Add([Windows.Documents.Run]::new($Text))
    $ui.History.Document.Blocks.Add($paragraph)
    while ($ui.History.Document.Blocks.Count -gt 160) {
        $ui.History.Document.Blocks.Remove($ui.History.Document.Blocks.FirstBlock)
    }
    $ui.History.ScrollToEnd()
}

function Clear-FyodorConversation {
    $ui.History.Document.Blocks.Clear()
    $ui.History.Visibility = 'Collapsed'
    $ui.Welcome.Visibility = 'Visible'
    $ui.TargetText.Text = 'No target selected'
    $ui.TargetText.ToolTip = $null
    $session.Selecting = $false
    $ui.Entry.Clear()
    $ui.Request.Clear()
}

function Start-FyodorCountdown([int]$Seconds) {
    Set-FyodorPhase 'busy' "Focus the target window in $Seconds s" '#FFD49E'
    $session.Deadline = [DateTime]::UtcNow.AddSeconds($Seconds)
}

function Receive-FyodorEvent($EventData) {
    if ($EventData.text -isnot [string]) { throw 'Invalid companion event.' }
    $text = $EventData.text
    switch -CaseSensitive ($EventData.type) {
        'prompt' {
            Set-FyodorPhase 'prompt' 'Ready' '#80DAB2'
            if ($window.IsActive) { [void]$ui.Entry.Focus() }
        }
        'confirm' {
            $ui.Request.Text = $text -replace '\s*\[y/N\]\s*$',''
            $ui.Request.ScrollToHome()
            Set-FyodorPhase 'confirm' 'Waiting for your approval' '#FFD49E'
            if ($window.IsActive) { [void]$ui.Decline.Focus() }
        }
        'status' {
            if ($text.StartsWith('Fyodor   /   ')) {
                $ui.Connection.Text = $text.Substring(13)
                $ui.Connection.ToolTip = $text
            } elseif ($text -eq 'Focus the target window within 3 seconds.') {
                $session.Selecting = $true
                Start-FyodorCountdown 3
            } elseif ($text.StartsWith('Conversation and window selection cleared.')) {
                Clear-FyodorConversation
            } elseif ($text.StartsWith('Contacting ') -or $text.StartsWith('Listening ')) {
                Set-FyodorPhase 'busy' $text
            } elseif (-not $text.StartsWith('/reset ')) {
                Add-FyodorMessage 'Session' $text '#AFC5DF'
            }
        }
        'message' {
            if ($session.Selecting -and $text.StartsWith('Target   ')) {
                $session.Selecting = $false
                $title = $text.Substring(9)
                $ui.TargetText.Text = if ($title) { $title } else { 'No titled window found' }
                $ui.TargetText.ToolTip = $ui.TargetText.Text
            } else {
                Add-FyodorMessage 'Fyodor' $text
            }
        }
        'error' {
            $session.Selecting = $false
            Add-FyodorMessage 'Error' $text '#FFAAA6'
        }
        default { throw 'Unsupported companion event.' }
    }
}

function Stop-FyodorSession {
    $timer.Stop()
    $child = $session.Process
    if ($child -is [Diagnostics.Process]) {
        # Only the process this window started and its descendants. PowerShell
        # 5.1 lacks Process.Kill(entireProcessTree), so use the same PID there.
        if (-not $child.HasExited) {
            if ($PSVersionTable.PSVersion.Major -ge 7) {
                $child.Kill($true)
            } else {
                $tool = Join-Path ([Environment]::SystemDirectory) 'taskkill.exe'
                $result = Start-Process -FilePath $tool -ArgumentList @('/PID', $child.Id, '/T', '/F') -Wait -PassThru -WindowStyle Hidden
                if ($result.ExitCode -ne 0 -and -not $child.HasExited) { throw 'Could not stop the companion process.' }
            }
            [void]$child.WaitForExit(1500)
        }
        $child.Dispose()
    }
    $session.Process = $session.Output = $session.ErrorOutput = $null
    $session.Selecting = $false
    $ui.Request.Clear()
    Set-FyodorPhase 'stopped' 'Session stopped' '#92A8C2'
}

function Write-FyodorAnswer([string]$Answer) {
    $line = (ConvertTo-Json -InputObject @{answer=$Answer} -Compress) + [char]10
    $bytes = $utf8.GetBytes($line)
    $pipe = $session.Process.StandardInput.BaseStream
    $pipe.Write($bytes, 0, $bytes.Length)
    $pipe.Flush()
}

function Send-FyodorAnswer([string]$Answer) {
    if ($session.Phase -notin @('prompt','confirm') -or [string]::IsNullOrWhiteSpace($Answer)) { return }
    $confirming = $session.Phase -eq 'confirm'
    if ($confirming -and $Answer -cnotin @('y','n')) { return }
    $refocus = $confirming -and $Answer -ceq 'y' -and
        $ui.Request.Text.Contains('Refocus the target within 8 seconds after approval.')
    try {
        Write-FyodorAnswer $Answer
        if ($confirming) {
            $ui.Request.Clear()
        } elseif ($Answer.Trim() -cnotin @('/voice','/target','/reset','/quit')) {
            Add-FyodorMessage 'You' $Answer '#80DAB2'
        }
        if ($refocus) { Start-FyodorCountdown 8 }
        else { Set-FyodorPhase 'busy' 'Working' }
    } catch {
        Add-FyodorMessage 'Error' $_.Exception.Message '#FFAAA6'
        Stop-FyodorSession
    }
}

function Submit-FyodorEntry {
    if ($session.Phase -ne 'prompt' -or [string]::IsNullOrWhiteSpace($ui.Entry.Text)) { return }
    Send-FyodorAnswer $ui.Entry.Text
    if ($session.Phase -eq 'busy') { $ui.Entry.Clear() }
}

# Quote a single Windows process argument. ProcessStartInfo.ArgumentList
# isn't present on Windows PowerShell 5.1.
function ConvertTo-FyodorArgument([string]$Value) {
    '"' + (($Value -replace '(\\*)"', '$1$1\"') -replace '(\\+)$', '$1$1') + '"'
}

function Start-FyodorSession {
    if ($session.Process) { return }
    Clear-FyodorConversation
    Set-FyodorPhase 'busy' 'Starting'
    try {
        $node = $env:FYODOR_COMPANION_NODE
        if (-not $node) {
            $node = Join-Path $PSScriptRoot 'node.exe'
            if (-not [IO.File]::Exists($node)) {
                foreach ($folder in ($env:Path -split ';')) {
                    if ($folder -notmatch '^[a-zA-Z]:[\\/]') { continue }
                    $candidate = [IO.Path]::Combine($folder, 'node.exe')
                    if ([IO.File]::Exists($candidate)) {
                        $node = $candidate
                        break
                    }
                }
            }
        }
        if ($node -notmatch '^[a-zA-Z]:[\\/]' -or -not [IO.File]::Exists($node)) {
            throw 'Set FYODOR_COMPANION_NODE to the full path of node.exe, then choose Restart.'
        }
        $agent = Join-Path $PSScriptRoot 'fyodor_agent.mjs'
        if (-not [IO.File]::Exists($agent)) { throw 'fyodor_agent.mjs is missing beside the companion.' }
        $parts = @('--',$agent,'--desktop','--stdio-ui')
        $options = [ordered]@{workspace=$Workspace; model=$Model; endpoint=$Endpoint;
                              provider=$Provider; protocol=$Protocol; 'key-env'=$KeyEnv}
        foreach ($key in $options.Keys) {
            if ($options[$key]) { $parts += "--$key=$($options[$key])" }
        }
        $start = [Diagnostics.ProcessStartInfo]::new()
        $start.FileName = $node
        $start.EnvironmentVariables.Remove('NODE_OPTIONS')
        $start.Arguments = ($parts | ForEach-Object { ConvertTo-FyodorArgument $_ }) -join ' '
        $start.WorkingDirectory = (Get-Location).ProviderPath
        $start.UseShellExecute = $false
        $start.CreateNoWindow = $true
        $start.RedirectStandardInput = $true
        $start.RedirectStandardOutput = $true
        $start.RedirectStandardError = $true
        $start.StandardOutputEncoding = $utf8
        $start.StandardErrorEncoding = $utf8
        $session.Process = [Diagnostics.Process]::Start($start)
        $session.Output = $session.Process.StandardOutput.ReadLineAsync()
        $session.ErrorOutput = $session.Process.StandardError.ReadLineAsync()
        $timer.Start()
    } catch {
        Add-FyodorMessage 'Startup error' $_.Exception.Message '#FFAAA6'
        Stop-FyodorSession
    }
}

function Update-FyodorSession {
    try {
        # Poll completed reads on the WPF dispatcher. Interactive model calls
        # can take minutes and must never block the window or its Stop button.
        $child = $session.Process
        if (-not $child) { return }
        foreach ($stream in 'Output','ErrorOutput') {
            $source = if ($stream -eq 'Output') { $child.StandardOutput } else { $child.StandardError }
            for ($i=0; $i -lt 24 -and $session[$stream] -and $session[$stream].IsCompleted; $i++) {
                $line = $session[$stream].GetAwaiter().GetResult()
                if ($null -eq $line) { $session[$stream] = $null; break }
                $session[$stream] = $source.ReadLineAsync()
                if ($stream -eq 'Output') {
                    Receive-FyodorEvent (ConvertFrom-Json -InputObject $line)
                } elseif ($line) {
                    Add-FyodorMessage 'Agent' $line '#FFAAA6'
                }
            }
        }
        if ($session.Deadline) {
            $seconds = [Math]::Ceiling(($session.Deadline - [DateTime]::UtcNow).TotalSeconds)
            $ui.StateText.Text = if ($seconds -gt 0) { "Focus the target window in $seconds s" } else { 'Working' }
        }
        if ($child.HasExited -and -not $session.Output -and -not $session.ErrorOutput) { Stop-FyodorSession }
    } catch {
        Add-FyodorMessage 'Connection error' $_.Exception.Message '#FFAAA6'
        Stop-FyodorSession
    }
}

$timer.Add_Tick({ Update-FyodorSession })
$ui.DragRegion.Add_MouseLeftButtonDown({ $window.DragMove() })
$ui.Minimize.Add_Click({ $window.WindowState = 'Minimized' })
$ui.CloseButton.Add_Click({ $window.Close() })
$ui.StopButton.Add_Click({
    if ($session.Phase -eq 'stopped') { Start-FyodorSession } else { Stop-FyodorSession }
})
$ui.Approve.Add_Click({ Send-FyodorAnswer 'y' })
$ui.Decline.Add_Click({ Send-FyodorAnswer 'n' })
$ui.Voice.Add_Click({ Send-FyodorAnswer '/voice' })
$ui.Target.Add_Click({ Send-FyodorAnswer '/target' })
$ui.ResetButton.Add_Click({ Send-FyodorAnswer '/reset' })
$ui.SendButton.Add_Click({ Submit-FyodorEntry })
$ui.Entry.Add_TextChanged({
    $ui.Hint.Visibility = if ($ui.Entry.Text.Length) { 'Collapsed' } else { 'Visible' }
    $ui.SendButton.IsEnabled = -not [string]::IsNullOrWhiteSpace($ui.Entry.Text)
})
$ui.Entry.Add_PreviewKeyDown({
    param($sender, $eventArgs)
    if ($eventArgs.Key -eq 'Return' -and [Windows.Input.Keyboard]::Modifiers -eq 'None') {
        $eventArgs.Handled = $true
        Submit-FyodorEntry
    }
})
$window.Add_PreviewKeyDown({
    param($sender, $eventArgs)
    if ($eventArgs.Key -eq 'Escape' -and $session.Phase -eq 'confirm') {
        $eventArgs.Handled = $true
        Send-FyodorAnswer 'n'
    }
})
$window.Add_Closed({
    if ($session.Process -and $session.Phase -eq 'prompt') {
        try {
            Write-FyodorAnswer '/quit'
            [void]$session.Process.WaitForExit(500)
        } catch { }
    }
    Stop-FyodorSession
})

if ($CheckUI) {
    # Exercise the visual states without showing a window, starting Node,
    # contacting a provider, accessing the microphone or sending any input.
    $inputStream = [IO.MemoryStream]::new()
    $outputStream = [IO.StringReader]::new((@(
        '{"type":"status","text":"Focus the target window within 3 seconds."}'
        '{"type":"message","text":"Target   Test window"}'
        '{"type":"confirm","text":"Approve? Refocus the target within 8 seconds after approval.  [y/N] "}'
    ) -join [char]10))
    $session.Process = @{StandardInput=@{BaseStream=$inputStream}; StandardOutput=$outputStream; HasExited=$false}
    $session.Output = $outputStream.ReadLineAsync()
    Update-FyodorSession
    if ($ui.TargetText.Text -ne 'Test window' -or $ui.Request.Text -notlike 'Approve*approval.' -or
        $ui.Review.Visibility -ne 'Visible') { throw 'Approval state failed.' }
    Send-FyodorAnswer 'y'
    if (-not $session.Deadline) { throw 'Refocus countdown failed.' }
    Receive-FyodorEvent @{type='message';text='Example reply'}
    Receive-FyodorEvent @{type='prompt';text='You > '}
    $sample = 'A "quoted" message' + [char]10 + [char]0x96EA
    $ui.Entry.Text = $sample
    $window.Measure([Windows.Size]::new($window.Width, $window.Height))
    $window.Arrange([Windows.Rect]::new(0, 0, $window.Width, $window.Height))
    if (-not $ui.SendButton.IsEnabled -or $ui.History.Document.Blocks.Count -ne 1) { throw 'Composer state failed.' }
    Submit-FyodorEntry
    $lines = $utf8.GetString($inputStream.ToArray()).TrimEnd().Split([char]10)
    if ($lines.Count -ne 2 -or (ConvertFrom-Json $lines[0]).answer -cne 'y' -or
        (ConvertFrom-Json $lines[1]).answer.Replace([string][char]13,'') -cne $sample) { throw 'UTF-8 JSON lines failed.' }
    Stop-FyodorSession
    $outputStream.Dispose()
    $inputStream.Dispose()
    Clear-FyodorConversation
    $window.Close()
    Write-Output 'Fyodor Companion layout and state checks passed.'
    return
}

$window.Add_ContentRendered({ if ($null -eq $session.Process -and $session.Phase -eq 'stopped') { Start-FyodorSession } })
try { [void]$window.ShowDialog() } finally { Stop-FyodorSession }
