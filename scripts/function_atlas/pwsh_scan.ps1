using namespace System.Management.Automation.Language
$ErrorActionPreference='Stop'
$dir = Join-Path -Path $PWD.Path -ChildPath '.tools/function-atlas'
$list=Get-Content -LiteralPath "$dir/files.json" -Encoding UTF8 -Raw | ConvertFrom-Json
$defs=[Collections.Generic.List[object]]::new()
$edges=[Collections.Generic.List[object]]::new()
$issues=[Collections.Generic.List[object]]::new()
function Get-AtlasCommandLabel([string]$command) {
    # Absolute executable paths may expose an author's user and install directories.
    # Match separators independently of the OS running this scanner.
    if ($command -match '^(?:[a-zA-Z]:[\\/]|[\\/])') {
        return ($command -split '[\\/]')[-1]
    }
    return $command
}
foreach ($path in $list) {
    if (!$path.EndsWith('.ps1')){continue}
    $tokens=$null
    $err=$null
    $ast=[Parser]::ParseFile((Join-Path -Path $PWD.Path -ChildPath $path),[ref]$tokens,[ref]$err)
    if($err.Count){$issues.Add(@($path,"PowerShell parser reported $($err.Count) errors"))}
    $localFns=@{}
    $nodes=@{}
    foreach($fn in $ast.FindAll({param($it) $it -is [FunctionDefinitionAst] -or $it -is [ScriptBlockExpressionAst]},$true)){
        $num=$defs.Count
        $nodes[$fn]=$num
        $x=$fn.Extent
        if($fn -is [FunctionDefinitionAst]){
            $name=$fn.Name
            $kind='function'
            $localFns[$name]=$num
        }else{
            $name="block at $($x.StartLineNumber).$($x.StartColumnNumber)"
            if ($fn.Parent -is [InvokeMemberExpressionAst]) {$name=$fn.Parent.Member.Value+" handler"}
            if ($fn.Parent -is [CommandAst]) {$name=(Get-AtlasCommandLabel $fn.Parent.GetCommandName())+" block"}
            $kind='script block'
        }
        $defs.Add(@($path,$x.StartLineNumber,$x.EndLineNumber,$name,$kind))
    }
    foreach($expr in $ast.FindAll({param($it) $it -is [CommandAst] -or $it -is [InvokeMemberExpressionAst]},$true)){
        $parent=$expr.Parent
        while($null -ne $parent -and !$nodes.ContainsKey($parent)){$parent=$parent.Parent}
        $from=$path
        if($null -ne $parent){$from=$nodes[$parent]}
        $line=$expr.Extent.StartLineNumber
        $k="external"
        if ($expr -is [CommandAst]){
            $name=Get-AtlasCommandLabel $expr.GetCommandName()
            if(!$name){$name=$expr.CommandElements[0].Extent.Text; $to=@('Indirect',$name);$k='indirect'}
            elseif($localFns.ContainsKey($name)){$to=$localFns[$name];$k='call'}
            else{$to=@('PowerShell',$name)}
            $argsList=$expr.CommandElements
        }else{
            $member=$expr.Member.Value
            if(!$member){continue}
            if ($expr.Static){$to=@('.NET',($expr.Expression.Extent.Text+'::'+$member))}
            else{$to=@('Indirect',('.'+$member));$k='indirect'}
            $argsList=$expr.Arguments
        }
        $edges.Add(@($from,$to,$line,$k))
        foreach($argument in $argsList){
            if($argument -and $nodes.ContainsKey($argument)){$edges.Add(@($to,$nodes[$argument],$line,'callback'))}
        }
    }
}
$data=[ordered]@{defs=$defs;edges=$edges;issues=$issues}
[IO.File]::WriteAllText("$dir/pwsh.json",($data | ConvertTo-Json -Compress -Depth 10), [Text.UTF8Encoding]::new($false))
"PowerShell definitions $($defs.Count), edges $($edges.Count), issues $($issues.Count)"
