import sys
from trellis.harness.governance.shell import Shell
from trellis.harness.adapters import claude as c
cwd=sys.argv[1]
sh=Shell(cwd)
out=cwd.rsplit('/',1)[0]+'/scripts/plot_weekly.py'
print('Write inside cwd keeps:', sh.keeps('Write',{'file_path':cwd+'/outputs/x.py'}))
print('Write to ../scripts keeps:', sh.keeps('Write',{'file_path':out}))
print('Bash in CLAUDE_SHELLS (let through whatever it writes):', 'Bash' in c.CLAUDE_SHELLS)
print('Bash heredoc to same path read_only:', sh.read_only('Bash',{'command':f"cat > {out} <<'EOF'\nx\nEOF"}))
