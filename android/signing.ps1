# Windows PowerShell 7 release signing. Only the signing subprocess receives
# the keystore credential. It is absent from command lines and build files.
function Invoke-FyodorSignerTool {
    param([string]$Tool, [string[]]$Arguments, [byte[]]$Secret)
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $Tool
    $start.WorkingDirectory = (Get-Location).ProviderPath
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    foreach ($arg in $Arguments) { $start.ArgumentList.Add($arg) }
    foreach ($option in 'JAVA_TOOL_OPTIONS','_JAVA_OPTIONS','JDK_JAVA_OPTIONS') {
        [void]$start.Environment.Remove($option)
    }
    $start.Environment['FYODOR_SIGNING_PASS'] = [Convert]::ToBase64String($Secret)
    $process = [Diagnostics.Process]::Start($start)
    try {
        $process.StandardInput.Close()
        $process.WaitForExit()
        if ($process.ExitCode) { throw 'Android signing tool failed.' }
    } finally {
        [void]$start.Environment.Remove('FYODOR_SIGNING_PASS')
        $process.Dispose()
    }
}

function Invoke-FyodorReleaseSigning {
    param([string]$Jdk, [string]$Signer, [switch]$Initialize)
    $root = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Fyodor\signing\android'
    $store = Join-Path $root 'fyodor-release.p12'
    $credential = Join-Path $root 'credential.dpapi'
    $certificate = Join-Path $root 'release.cer'
    $alias = 'fyodor-android-release'
    $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
    $keytool = Join-Path $Jdk 'bin\keytool.exe'
    $java = Join-Path $Jdk 'bin\java.exe'
    $scope = [Security.Cryptography.DataProtectionScope]::CurrentUser
    if ($Initialize) {
        if (Test-Path -LiteralPath $root) { throw 'Release identity directory exists. Refusing to overwrite it.' }
        $directory = New-Item -ItemType Directory -Path $root
        $acl = [Security.AccessControl.DirectorySecurity]::new()
        $acl.SetOwner($sid)
        $acl.SetAccessRuleProtection($true, $false)
        $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
            $sid, 'FullControl', 'ObjectInherit,ContainerInherit', 'None', 'Allow'))
        Set-Acl -LiteralPath $directory.FullName -AclObject $acl
    }
    $paths = if ($Initialize) { @($root) } else { @($root,$store,$credential,$certificate) }
    foreach ($path in $paths) {
        if (!(Test-Path -LiteralPath $path)) { throw 'Missing Android release identity. Restore the original signing files.' }
        $item = Get-Item -LiteralPath $path -Force
        $acl = Get-Acl -LiteralPath $path
        $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            ($path -eq $root -and !$acl.AreAccessRulesProtected) -or
            $acl.GetOwner([Security.Principal.SecurityIdentifier]) -ne $sid -or
            $rules.Count -ne 1 -or $rules[0].IdentityReference -ne $sid -or
            $rules[0].AccessControlType -ne 'Allow') {
            throw 'Release signing files must be private to the current Windows user.'
        }
    }
    $secret = $null
    try {
        if ($Initialize) {
            $secret = [byte[]]::new(48)
            $random = [Security.Cryptography.RandomNumberGenerator]::Create()
            try { $random.GetBytes($secret) } finally { $random.Dispose() }
            $protected = [Security.Cryptography.ProtectedData]::Protect($secret, $null, $scope)
            [IO.File]::WriteAllBytes($credential, $protected)
            Invoke-FyodorSignerTool $keytool @(
                '-genkeypair','-alias',$alias,'-keyalg','RSA','-keysize','4096','-sigalg','SHA256withRSA',
                '-validity','14610','-keystore',$store,'-storetype','PKCS12','-storepass:env','FYODOR_SIGNING_PASS',
                '-dname','CN=Fyodor Android Release,O=Fyodor','-noprompt'
            ) $secret
            Invoke-FyodorSignerTool $keytool @(
                '-exportcert','-alias',$alias,'-keystore',$store,'-storetype','PKCS12',
                '-storepass:env','FYODOR_SIGNING_PASS','-file',$certificate
            ) $secret
        } else {
            $secret = [Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($credential), $null, $scope)
        }
        Invoke-FyodorSignerTool $java @(
            '-jar',$Signer,'sign','--ks',$store,'--ks-key-alias',$alias,'--ks-type','PKCS12',
            '--ks-pass','env:FYODOR_SIGNING_PASS','--debuggable-apk-permitted','false',
            '--v2-signing-enabled','true','--v3-signing-enabled','true','--v4-signing-enabled','false',
            '--out','signed.apk','aligned.apk'
        ) $secret
    } finally {
        if ($secret) { [Array]::Clear($secret, 0, $secret.Length) }
    }
    $report = & $java -jar $Signer verify --verbose --print-certs signed.apk
    if ($LASTEXITCODE) { throw 'Release APK signature verification failed.' }
    $fingerprint = (Get-FileHash -LiteralPath $certificate -Algorithm SHA256).Hash
    if (!($report -match "^Signer #1 certificate SHA-256 digest: $fingerprint$") -or
        !($report -match '^Number of signers: 1$') -or
        !($report -match '^Verified using v2 scheme .*: true$') -or
        !($report -match '^Verified using v3 scheme .*: true$')) {
        throw 'Unexpected Android release signer or signature scheme.'
    }
    Write-Host "Verified APK v2 and v3 using release certificate SHA-256 $fingerprint"
}
