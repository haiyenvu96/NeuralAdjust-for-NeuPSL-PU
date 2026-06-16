import os
import subprocess
import sys



def run_psl(config_path, output_path, jar_path=None, java_bin='java'):
    if jar_path is None:
        jar_path = "./psl-cli-2.4.0.jar"
    
    # java_home = "/home/java/jdk-11.0.21+9"
    # java_bin = os.path.join(java_home, "bin", "java")

    command = [
        java_bin,
        "-jar",
        jar_path,
        "--config", config_path,
        "--output", output_path
    ]

    print(f"Runnning PSL training code: '{' '.join(command)}'...")
    try:
        
        result = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        print("PSL executed successfully!")
    except subprocess.CalledProcessError as e:
        print("PSL execution failed with the following error:")
        print(e.stdout)
        print(e.stderr)

    # return result.stdout, result.stderr

if __name__=="__main__":
    config = sys.argv[1]
    output = sys.argv[2]
    run_psl(config, output)