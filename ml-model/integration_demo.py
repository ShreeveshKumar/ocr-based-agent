import json
import subprocess
import os

def classify_document(text):
    # Ensure we are pointing to the right directory
    base_dir = "smile-demo"
    input_path = os.path.join(base_dir, "input.json")
    output_path = os.path.join(base_dir, "output.json")

    # 1. Prepare input JSON
    input_data = {"text": text}
    with open(input_path, "w") as f:
        json.dump(input_data, f)

    # 2. Call Java CLI
    # In a real production setup, you would use:
    # java -jar target/smile-demo-1.0-SNAPSHOT.jar input.json output.json
    command = [
        "mvn", "exec:java", 
        "-Dexec.mainClass=com.example.cli.ClassifierCLI", 
        "-Dexec.args=input.json output.json"
    ]
    
    print(f"Running command: {' '.join(command)}")
    # We run the command INSIDE the smile-demo folder so it can find input.json and document.model
    result = subprocess.run(command, capture_output=True, text=True, cwd=base_dir)
    
    if result.returncode != 0:
        print("Error calling Java CLI:")
        print(result.stderr)
        return None

    # 3. Read output JSON
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            output_data = json.load(f)
            return output_data.get("documentType")
    else:
        print("Output file not found.")
        return None

if __name__ == "__main__":
    # Test with Aadhaar
    print("Test 1: Aadhaar")
    print(f"Result: {classify_document('My Aadhaar is 9999 8888 7777. Govt of India.')}")
    print("-" * 30)

    # Test with PAN
    print("Test 2: PAN")
    print(f"Result: {classify_document('Income Tax Dept. PAN: ABCDE1234F')}")
    print("-" * 30)
