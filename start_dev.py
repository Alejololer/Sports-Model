import subprocess
import sys
import time
import os
import signal
import platform

def main():
    print("=====================================================")
    print(" Sports Model Dev Environment - Starting Services... ")
    print("=====================================================")
    print("Press Ctrl+C to gracefully stop everything.\\n")

    processes = []
    root_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.join(root_dir, "backend")
    frontend_dir = os.path.join(root_dir, "frontend")

    # 1. Docker Compose Services (Database and Redis)
    print("-> Spinning up Docker services (db, redis)...")
    try:
        # Run detached
        docker_cmd = "docker-compose" if not os.path.exists(os.path.join(root_dir, "docker-compose.yml")) else "docker"
        docker_args = ["compose"] if docker_cmd == "docker" else []
        subprocess.run([docker_cmd, *docker_args, "up", "-d", "db", "redis"], cwd=root_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("   [Warning] Docker not found or not running. If using SQLite, this is fine.")

    # 2. Ollama
    print("-> Starting Ollama...")
    try:
        ollama_proc = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        processes.append(("Ollama", ollama_proc))
    except FileNotFoundError:
        print("   [Warning] 'ollama' not found in PATH.")

    # Paths for virtual environment
    if platform.system() == "Windows":
        python_exe = os.path.join(backend_dir, "venv", "Scripts", "python.exe")
        celery_exe = os.path.join(backend_dir, "venv", "Scripts", "celery.exe")
        npm_cmd = "npm.cmd"
    else:
        python_exe = os.path.join(backend_dir, "venv", "bin", "python")
        celery_exe = os.path.join(backend_dir, "venv", "bin", "celery")
        npm_cmd = "npm"

    # 3. Django Backend
    print("-> Starting Django Backend...")
    if os.path.exists(python_exe):
        backend_proc = subprocess.Popen([python_exe, "manage.py", "runserver"], cwd=backend_dir)
        processes.append(("Django Backend", backend_proc))
    else:
        print(f"   [Error] Virtual environment not found at {python_exe}. Is 'venv/' installed and dependencies present?")

    # 4. Celery Worker (Pool: solo for Windows)
    print("-> Starting Celery...")
    if os.path.exists(celery_exe):
        celery_proc = subprocess.Popen([celery_exe, "-A", "core", "worker", "-l", "info", "--pool=solo"], cwd=backend_dir)
        processes.append(("Celery", celery_proc))
    else:
        print(f"   [Error] Celery not found in venv. Ensure it's inside requirements.txt.")

    # 5. Next.js Frontend
    print("-> Starting Next.js Frontend...")
    try:
        frontend_proc = subprocess.Popen([npm_cmd, "run", "dev"], cwd=frontend_dir)
        processes.append(("Next.js Frontend", frontend_proc))
    except FileNotFoundError:
        print(f"   [Error] npm not found. Is Node.js installed?")

    print("\\n[INFO] All critical services initiated. Waiting for shutdown signal (Ctrl+C)...\\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\\nShutdown signal received! Terminating processes...")
    finally:
        for name, proc in reversed(processes):
            print(f"Terminating {name} (PID: {proc.pid})...")
            try:
                if platform.system() == "Windows":
                    subprocess.call(['taskkill', '/F', '/T', '/PID', str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    proc.terminate()
            except Exception as e:
                print(f"   [Error] Failed to terminate {name}: {e}")
        
        print("Stopping Docker services...")
        try:
            docker_cmd = "docker-compose" if not os.path.exists(os.path.join(root_dir, "docker-compose.yml")) else "docker"
            docker_args = ["compose"] if docker_cmd == "docker" else []
            subprocess.run([docker_cmd, *docker_args, "stop", "db", "redis"], cwd=root_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

        print("Cleanup complete. Environment cleanly shut down.")

if __name__ == '__main__':
    main()