from huggingface_hub import snapshot_download, login
import os

def download_model():
    """
    从 Hugging Face 下载 CodeLlama-34b-Instruct-hf 模型
    """
    # 在脚本开始时以编程方式进行登录
    print("Hugging Face Login")
    print("请将您的 Hugging Face Access Token 粘贴到下面并按回车键。")
    login()
    
    model_id = "codellama/CodeLlama-34b-Instruct-hf"
    local_dir = "/home/zzw/Desktop/binSleuth/model"
    
    print(f"\n登录成功！开始下载模型: {model_id}")
    print(f"保存路径: {local_dir}")
    
    try:
        # 下载模型
        snapshot_download(
            repo_id=model_id,
            local_dir=local_dir,
        )
        print(f"\n模型下载完成！保存在: {os.path.abspath(local_dir)}")
        
    except Exception as e:
        print(f"\n下载失败: {str(e)}")
        print("提示: 请确保已在 Hugging Face 网站上同意 CodeLlama 的使用条款。")

if __name__ == "__main__":
    download_model()
