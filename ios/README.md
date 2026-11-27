# 只用 Windows，把原生检测 App 装到 iPhone

打开 App，在输入框里填写要找的物体（例如 `a red mug` 或 `a person in a red shirt`），点「检测」后，后置相机会实时框出最匹配的目标并显示置信度和 FPS。推荐使用英文描述；换目标时输入新描述再点「检测」。两份官方模型和 CLIP 词表随 App 打包，推理和文字编码都在手机本机运行，无需联网，不上传或保存画面。需要 iOS 18 或以上，iPhone 15 Pro / iOS 27.2 满足这个版本要求。

整个流程是 **Windows 上传源码 → GitHub 编译 → 下载 `.ipa` → Windows 用 USB 安装到 iPhone**。不用买 Mac、租 Mac 或装 Python。GitHub 只负责编译，不负责推理，也不需要你的 Apple 账号。

## 1. 把本地代码推到你自己的 GitHub

1. 登录 GitHub，打开 [Ref-YOLO-World 原仓库](https://github.com/sakusaku3939/Ref-YOLO-World)，右上角点 **Fork → Create fork**，保留仓库名 `Ref-YOLO-World`。已有同名 fork 就用现有的。公开仓库的 [GitHub Actions 标准 macOS 构建机](https://docs.github.com/en/actions/reference/runners/github-hosted-runners#standard-github-hosted-runners-for-public-repositories) 免费使用。
2. 在 Windows 打开 **PowerShell**，运行下面的命令。`gh auth login` 会打开浏览器让你授权 **GitHub**（不是 Apple）。

```powershell
Set-Location D:\Ref-YOLO-World
gh auth login --hostname github.com --git-protocol https --web --scopes workflow
gh auth setup-git
$owner = gh api user --jq .login
git add .gitignore README.md ios .github/workflows/build-ios.yml
git commit -m "Add native iPhone camera demo"
git push "https://github.com/$owner/Ref-YOLO-World.git" HEAD:main
```

- 如果 `gh` 不存在，安装 [GitHub CLI](https://cli.github.com/) 后重新打开 PowerShell。
- 如果 Git 提示 `Author identity unknown`，先运行 `git config user.name "你的名字"` 和 `git config user.email "你的 GitHub 邮箱"`，然后重试 `git commit`。如果推送报缺少 `workflow` 权限，运行 `gh auth refresh -h github.com -s workflow` 后重试。
- 推送目标是**你自己的 fork**，不是原作者的仓库。这里只提交源码，不提交两份大模型或安装包。如果提示远程已有其他提交，不要强制推送，先检查自己的 fork。

## 2. 在 GitHub 上打包

1. 打开你自己的 `github.com/你的用户名/Ref-YOLO-World`，点 **Actions**。如果页面问是否启用工作流，点启用。
2. 左侧点 **Build iPhone App**，右侧点 **Run workflow**，确认分支是 `main`，再点绿色的 **Run workflow**。
3. 等这一条任务变成绿色勾号，点进任务，在页面底部 **Artifacts** 下载 **RefYOLOCamera**。下载的是 ZIP，**解压一次**，取出 `RefYOLOCamera.ipa`。不要把 `.ipa` 本身再解压。

工作流跑在 GitHub 提供的 `xcode-27` 构建机上，自动下载并校验两份 Core ML 模型和 CLIP 词表。这个 `.ipa` **还没签名**，不能直接从 iPhone 的「文件」App 安装。任务如果失败，点进红色步骤看日志；如果找不到工作流，先确认你自己的仓库 `main` 分支上已经出现 `.github/workflows/build-ios.yml`。

## 3. 在 Windows 签名并通过 USB 安装

1. 从 [Sideloadly 官网](https://sideloadly.io/#download) 下载 Windows 版。按它的提示安装苹果官网版 iTunes 和 iCloud，不是 Microsoft Store 版。
2. 使用能传数据的 USB 线连接 iPhone。保持手机解锁，在手机上点「信任此电脑」，在 Sideloadly 里选中你的 iPhone。
3. 把 `RefYOLOCamera.ipa` 拖进 Sideloadly，使用 **Apple ID Sideload**（默认模式），填写自己的 Apple 账号，点 **Start**。如果需要验证码，只在你自己电脑的工具里输入，不要发给别人，也不要写进 GitHub。
4. 如果手机提示需要开发者模式，在「设置 → 隐私与安全性 → 开发者模式」开启，按提示重启并确认。如果提示「不受信任的开发者」，去「设置 → 通用 → VPN 与设备管理」信任刚刚用于签名的开发者。

不需要越狱。免费 Apple 账号签名通常 **7 天**有效，到期前用同一个账号刷新或重新安装。

## 4. 验证在 iPhone 本机运行

在主屏幕打开 **Ref YOLO Camera**，允许相机访问。输入 `the white cup`，点「检测」，再将相机对准白色杯子。然后把输入改成其他物体，再点「检测」，确认框随描述改变。首次成功打开后，可以拔掉 USB 并开启飞行模式再试一次。

如果已经装过旧版，更新时用同一个 Apple 账号和相同的 Bundle ID 在 Sideloadly 安装新的 `.ipa`，可以覆盖旧版，不必重新 Fork。
