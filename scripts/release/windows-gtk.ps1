# Build a small, relocatable GTK runtime. Only paths in the installer inventory
# are eligible for packaging, even when other SDK tools are on PATH.
function Get-GtkPackage([string]$Prefix, [string]$Name, [string]$Archives) {
    $full = "mingw-w64-ucrt-x86_64-$Name"
    $db = Join-Path (Split-Path -Parent $Prefix) 'var\lib\pacman\local'
    if (Test-Path -LiteralPath $db) {
        $folder = @(Get-ChildItem -LiteralPath $db -Directory -Filter "$full-*" |
            Where-Object { (Get-Content -LiteralPath "$($_.FullName)\desc" -TotalCount 2)[1] -ceq $full })
        if ($folder.Count -eq 1) {
            $data = Get-Content -LiteralPath "$($folder[0].FullName)\desc" -Raw
            $version = [regex]::Match($data, '%VERSION%\s+(\S+)').Groups[1].Value
            $base = [regex]::Match($data, '%BASE%\s+(\S+)').Groups[1].Value
            if ($version -and $base) { return @($base, $version) }
        }
    }
    # A portable SDK may be extracted directly from UCRT64 package archives.
    if ($Archives) {
        $archive = @(Get-ChildItem -LiteralPath $Archives -File -Filter "$full-*.pkg.tar.zst" |
            Where-Object { $_.Name.Substring($full.Length + 1) -match '^[0-9]' })
        if ($archive.Count -eq 1) {
            $data = & tar.exe -xOf $archive[0].FullName .PKGINFO
            if ($LASTEXITCODE -or !($data -ccontains "pkgname = $full")) { throw "Invalid metadata for $full" }
            $base = ($data -like 'pkgbase = *') -replace '^pkgbase = ', ''
            $version = ($data -like 'pkgver = *') -replace '^pkgver = ', ''
            if ($base -and $version) { return @($base, $version) }
        }
    }
    throw "Missing package metadata for $full. Use an installed UCRT64 SDK or specify -GtkPackageDirectory."
}

function Get-GtkRuntime([string]$Root, [string]$Cache, [string]$Archives, $Files, $Text, $Data) {
    $prefix = [regex]::Match($Cache, '(?m)^GTK4_PREFIX:INTERNAL=(.+)$').Groups[1].Value.Trim()
    $gcc = [regex]::Match($Cache, '(?m)^CMAKE_C_COMPILER:[^=]+=(.+)$').Groups[1].Value.Trim()
    if (!$prefix -or !$gcc) { throw 'Expected a GTK4 UCRT64 CMake build.' }
    $prefix = (Get-Item -LiteralPath $prefix).FullName
    $compiler = (Get-Item -LiteralPath $gcc).Directory.Parent.FullName
    $packages = @{}
    $sources = @{}
    $inventory = Get-Content -LiteralPath "$Root\scripts\installer\gtk-runtime.txt"
    foreach ($row in $inventory) {
        $path, $package = $row.Split(' ')
        if ($package -eq 'notices') { continue }
        $source = $prefix
        if ($path -match '\.(dll|exe)$') {
            if (![IO.File]::Exists("$source\bin\$path")) { $source = $compiler }
            $Files[$path] = (Get-Item -LiteralPath "$source\bin\$path").FullName
        }
        if ($sources.ContainsKey($package) -and $sources[$package] -ne $source) {
            throw "Mixed SDK versions for $package"
        }
        $sources[$package] = $source
        if (!$packages.ContainsKey($package)) { $packages[$package] = @() }
        $packages[$package] += $path
    }

    $notice = [Text.StringBuilder]::new()
    $null = $notice.AppendLine("GTK runtime for Fyodor (Windows x64) - MSYS2 UCRT64")
    $null = $notice.AppendLine("Adwaita artwork by the GNOME Project. The DLLs are distributed unmodified.")
    $null = $notice.AppendLine("Source archives include build recipes, checksums and upstream source locations.")
    $licenses = [Text.StringBuilder]::new()
    foreach ($package in ($packages.Keys | Sort-Object)) {
        $source = $sources[$package]
        $base, $version = Get-GtkPackage $source $package $Archives
        $archiveVersion = $version -replace '^\d+:',''
        $null = $notice.AppendLine().AppendLine("mingw-w64-ucrt-x86_64-$package $version")
        $null = $notice.AppendLine(($packages[$package] -join ', '))
        $null = $notice.AppendLine("https://mirror.msys2.org/mingw/sources/$base-$archiveVersion.src.tar.zst")
        $null = $notice.AppendLine("https://github.com/msys2/MINGW-packages/tree/master/$base")
        $null = $notice.AppendLine("https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-$package")
        if ($package -like 'gst*') {
            # These MSYS2 packages declare LGPL-2.1-or-later in .PKGINFO
            # without a license file. Include the same text shipped by Cairo.
            $null = $licenses.AppendLine().AppendLine("=== $package / LGPL-2.1-or-later ===")
            $null = $licenses.AppendLine([IO.File]::ReadAllText("$prefix\share\licenses\cairo\COPYING-LGPL-2.1"))
            continue
        }
        $directory = "$source\share\licenses\$package"
        $entries = @(Get-ChildItem -LiteralPath $directory -File -Recurse | Sort-Object FullName)
        if (!$entries.Count) { throw "No license notices for $package" }
        foreach ($file in $entries) {
            $relative = $file.FullName.Substring($directory.Length + 1).Replace('\','/')
            $null = $licenses.AppendLine().AppendLine("=== $package / $relative ===")
            $null = $licenses.AppendLine([IO.File]::ReadAllText($file.FullName))
        }
    }
    $Text['gtk/NOTICE.txt'] = $notice.Append($licenses.ToString()).ToString()

    # Keep only GTK's own schemas. A global cache can contain unrelated apps.
    $scratch = [IO.Directory]::CreateDirectory((Join-Path ([IO.Path]::GetTempPath()) ('fy-gtk-' + [guid]::NewGuid().ToString('N')))).FullName
    $oldPath = $env:PATH
    try {
        $env:PATH = "$prefix\bin;$compiler\bin;$oldPath"
        Copy-Item -Path "$prefix\share\glib-2.0\schemas\org.gtk.gtk4.*.gschema.xml" -Destination $scratch
        if (![IO.File]::Exists("$scratch\org.gtk.gtk4.Settings.FileChooser.gschema.xml")) { throw 'Missing file chooser schema.' }
        & "$prefix\bin\glib-compile-schemas.exe" --strict $scratch
        if ($LASTEXITCODE) { throw 'Failed to compile GTK schemas.' }
        $Data['gtk/share/glib-2.0/schemas/gschemas.compiled'] = [IO.File]::ReadAllBytes("$scratch\gschemas.compiled")

        # GTK has fallback icons for common controls. Add only the symbolic
        # icons referenced by the application instead of the whole icon theme.
        $requested = Get-ChildItem -LiteralPath "$Root\gui" -File -Filter '*.c' |
            Select-String -AllMatches '"[a-z0-9-]+-symbolic"' | ForEach-Object { $_.Matches } |
            ForEach-Object { $_.Value.Trim('"') + '.svg' } | Sort-Object -Unique
        $icons = Get-ChildItem -LiteralPath "$prefix\share\icons\Adwaita" -File -Recurse -Filter '*.svg' |
            Where-Object { $requested -contains $_.Name } | Sort-Object Name -Unique
        if (Compare-Object $requested @($icons.Name)) { throw 'Adwaita does not provide the required desktop icons.' }
        $xml = @('<gresources><gresource prefix="/org/fyodor/icons">')
        foreach ($icon in $icons) {
            $path = $icon.FullName.Substring($prefix.Length + 1).Replace('\','/')
            $xml += '<file alias="' + $icon.Name + '" compressed="true">' + $path + '</file>'
        }
        $xml += '</gresource></gresources>'
        Set-Content -LiteralPath "$scratch\icons.xml" -Value $xml -Encoding ascii
        & "$prefix\bin\glib-compile-resources.exe" "--sourcedir=$prefix" "--target=$scratch\icons.bin" "$scratch\icons.xml"
        if ($LASTEXITCODE) { throw 'Failed to compile GTK icons.' }
        $Data['gtk/share/gtk-icons.gresource'] = [IO.File]::ReadAllBytes("$scratch\icons.bin")
    } finally {
        $env:PATH = $oldPath
        Get-ChildItem -LiteralPath $scratch -File | ForEach-Object { [IO.File]::Delete($_.FullName) }
        [IO.Directory]::Delete($scratch, $false)
    }
    foreach ($row in $inventory) {
        $path = $row.Split(' ')[0]
        if (!$Files.Contains($path) -and !$Text.Contains($path) -and !$Data.Contains($path)) {
            throw "Missing GTK file $path"
        }
    }
}
