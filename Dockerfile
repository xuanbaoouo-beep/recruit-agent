# 用官方 Python 精简版做底。
# 这里用 3.12 而不是 3.13：本机已经有这个镜像，可以直接复用，
# 不用再从 Docker Hub 拉（国内经常被拦）。我们的代码没有用到 3.13 的特性。
FROM python:3.12-slim

# 容器里的工作目录，后面的命令都在这里执行
WORKDIR /app

# 先只复制依赖清单并安装。
# 为什么分两步：Docker 按层缓存，只要 requirements.txt 没变，
# 下次构建会直接复用"装依赖"这一层，不用每次重装，构建快很多。
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 再复制其余代码。放后面是因为代码经常改，
# 改一次就重建这一层，但不影响上面的依赖层。
COPY . .

# 声明容器内部监听 8080。
# 注意它只是"说明书"，真正决定宿主机能不能访问的是 docker run 的 -p 参数。
EXPOSE 8080

# 容器启动时执行这条命令。
# --host 0.0.0.0 必须写：容器里的 127.0.0.1 指容器自己，
# 只有监听 0.0.0.0，宿主机才能通过端口映射访问到。
CMD ["uvicorn", "agent_server:app", "--host", "0.0.0.0", "--port", "8080"]
