# MAOD 的 Git 上手指南

Mac 上的 `~/Documents/Codex/MAOD` 是今后修改代码的位置。Git 在本地保存版本，GitHub 存放远程副本。研究服务器独立运行，推送代码不会触发重新分析。

## 1. 先看现状

```bash
cd ~/Documents/Codex/MAOD
git status -sb
git log --oneline --decorate -5
git remote -v
git ls-files
```

`main` 为主分支。没有 remote 时首次上传才添加。提交身份只设在这个仓库。用 `git config --local --list` 在本机查看，不要公开粘贴私有配置。

## 2. 首次连接 GitHub

在 Mac 安装和登录 GitHub CLI，已完成的步骤可以跳过。在浏览器中登录自己的 GitHub 账号。不要发送密码、令牌或验证码给他人。

```bash
brew install gh
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
gh api user --jq .login
```

确认显示 kavka0026-design。已有公开仓库和 origin，勿重复创建。首次在新电脑使用时，可用 `git clone https://github.com/kavka0026-design/MAOD.git` 下载代码。进入仓库后用以下命令核对状态。

```bash
git remote -v
git fetch origin
git status -sb
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

无本地修改或新提交且已同步时，最后两个提交号应一致。公开仓库的提交历史可被任何人读取。提交前逐项核对 diff，包括脚本里的路径、标识和研究输出。

## 3. 一次修改的完整练习

有远程后，从干净的 main 开始。在自己本机编辑 README.md，增加一行近期计划并保存。

```bash
git switch main
git pull --ff-only
git switch -c docs/validation-plan
open -e README.md
```

保存并关闭编辑器后，逐行执行。

```bash
git status -sb
git diff -- README.md
git add README.md
git diff --cached
git commit -m "记录第二部分的内部验证计划"
git push -u origin docs/validation-plan
```

在 GitHub 上创建 Pull Request，检查 Files changed，确认只含计划内容后合并。再回本机同步。

```bash
git switch main
git pull --ff-only
```

后续每个任务换一个分支名。小幅改动也可直接在 main 上修改、审阅、提交并 git push。一次只提交同一目的的文件。

## 4. 纠错

- 看工作区改动用 `git diff`。看准备提交的内容用 `git diff --cached`。新建文件在 add 后才会出现在后者。
- 误暂存 README 时用 `git restore --staged README.md`，本地修改仍保留。
- 查看旧版用 `git show HEAD~1:README.md`。确认要撤销某次已经共享的提交时用 git revert 加提交号，生成反向提交，复查后再推送。
- Git 看不到新文件时用 `git check-ignore -v 文件路径`。仓库只放指定目录的代码和文档，新增目录时先审查 .gitignore。不要用强制添加绕过检查。
- 忽略规则不能清除已提交的内容。发现意外包含敏感信息时停下推送，先核查历史与访问范围。
- GitHub 的推送只传 Git 追踪的历史。服务器上传继续单独使用 scp。不要把数据、日志、私钥或完整服务器输出复制到仓库。
