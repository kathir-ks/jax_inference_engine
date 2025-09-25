"""TPU deployment examples and automation scripts."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Dict, List


class TPUDeploymentManager:
    """Manage TPU deployments for the JAX Inference Engine."""

    def __init__(self, project_id: str, zone: str = "us-east5-a"):
        self.project_id = project_id
        self.zone = zone

    def create_single_host_tpu(
        self,
        tpu_name: str,
        accelerator_type: str = "v5litepod-8",
        preemptible: bool = False,
        disk_size: int = 100,
    ) -> bool:
        """Create a single-host TPU for inference."""

        print(f"Creating single-host TPU: {tpu_name}")
        print(f"  Type: {accelerator_type}")
        print(f"  Zone: {self.zone}")
        print(f"  Preemptible: {preemptible}")

        cmd = [
            "gcloud", "compute", "tpus", "tpu-vm", "create", tpu_name,
            f"--zone={self.zone}",
            f"--project={self.project_id}",
            f"--accelerator-type={accelerator_type}",
            "--version=v2-alpha-tpuv5-lite",
            f"--disk-size={disk_size}",
        ]

        if preemptible:
            cmd.append("--preemptible")

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("✅ TPU created successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create TPU: {e.stderr}")
            return False

    def create_multi_host_tpu(
        self,
        tpu_name: str,
        accelerator_type: str = "v5litepod-16",
        use_queued_resource: bool = True,
        disk_size: int = 200,
    ) -> bool:
        """Create a multi-host TPU slice."""

        print(f"Creating multi-host TPU: {tpu_name}")
        print(f"  Type: {accelerator_type}")
        print(f"  Queued resource: {use_queued_resource}")

        if use_queued_resource:
            # Use queued resources for better availability
            cmd = [
                "gcloud", "compute", "tpus", "queued-resources", "create", f"{tpu_name}-queued",
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                f"--accelerator-type={accelerator_type}",
                "--runtime-version=v2-alpha-tpuv5-lite",
                f"--node-id={tpu_name}",
            ]
        else:
            # Direct creation
            cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "create", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                f"--accelerator-type={accelerator_type}",
                "--version=v2-alpha-tpuv5-lite",
                f"--disk-size={disk_size}",
            ]

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("✅ Multi-host TPU created successfully")

            if use_queued_resource:
                print("⏳ Queued resource created. TPU will be provisioned when available.")

            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create multi-host TPU: {e.stderr}")
            return False

    def install_dependencies(self, tpu_name: str, multi_host: bool = False) -> bool:
        """Install dependencies on TPU VM(s)."""

        print(f"Installing dependencies on {tpu_name}...")

        # Create installation script
        install_script = """#!/bin/bash
set -e

echo "Updating system packages..."
sudo apt update && sudo apt install -y git python3-pip

echo "Installing JAX with TPU support..."
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

echo "Installing ML dependencies..."
pip install flax>=0.9.0 optax>=0.2.0 chex>=0.1.86 orbax-checkpoint>=0.5.0

echo "Installing model and tokenization dependencies..."
pip install transformers>=4.40.0 tokenizers>=0.19.0 sentencepiece>=0.2.0

echo "Installing PyTorch CPU for model loading..."
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "Installing serving dependencies..."
pip install fastapi>=0.111.0 uvicorn>=0.30.0 pydantic>=2.7.0

echo "Cloning JAX Inference Engine..."
git clone https://github.com/your-repo/jax-inference-engine.git
cd jax-inference-engine
pip install -e .

echo "Installation completed successfully!"

# Test installation
python3 -c "
import jax
print(f'JAX version: {jax.__version__}')
print(f'Devices: {jax.devices()}')
print('✅ Installation verified!')
"
"""

        # Write script to temporary file
        script_path = "/tmp/tpu_install.sh"
        with open(script_path, 'w') as f:
            f.write(install_script)

        try:
            # Copy script to TPU
            scp_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "scp",
                script_path, f"{tpu_name}:",
                f"--zone={self.zone}",
                f"--project={self.project_id}",
            ]

            if multi_host:
                scp_cmd.append("--worker=all")

            subprocess.run(scp_cmd, check=True)

            # Execute script
            ssh_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "ssh", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                "--command=chmod +x tpu_install.sh && ./tpu_install.sh",
            ]

            if multi_host:
                ssh_cmd.append("--worker=all")

            subprocess.run(ssh_cmd, check=True)

            print("✅ Dependencies installed successfully")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install dependencies: {e}")
            return False
        finally:
            # Clean up
            if os.path.exists(script_path):
                os.remove(script_path)

    def deploy_model(
        self,
        tpu_name: str,
        model_path: str,
        multi_host: bool = False,
        port: int = 8000,
    ) -> bool:
        """Deploy inference model to TPU."""

        print(f"Deploying model to {tpu_name}...")
        print(f"  Model path: {model_path}")
        print(f"  Multi-host: {multi_host}")

        # Create deployment script
        deploy_script = f"""#!/bin/bash
set -e

cd jax-inference-engine

echo "Starting inference server..."
python3 -c "
import jax
from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config

# Initialize distributed JAX if multi-host
{'jax.distributed.initialize()' if multi_host else ''}

print(f'Running on {{jax.device_count()}} TPU devices')

# Create configuration
config = get_default_config('llama-7b')
config.hardware.device_type = 'tpu'
config.hardware.num_devices = jax.device_count()

# Multi-host settings
{'config.hardware.model_parallel_size = min(16, jax.device_count())' if multi_host else ''}
{'config.hardware.data_parallel_size = jax.device_count() // config.hardware.model_parallel_size' if multi_host else ''}

print('Creating inference engine...')
engine = InferenceEngine(config)

print('Loading model and tokenizer...')
engine.load_model('{model_path}')
engine.load_tokenizer('{model_path}')

print('Warming up model...')
engine.warmup()

print('Model deployed successfully!')
print(f'Ready to serve on port {port}')

# Start server (simplified - in production, use proper server)
import time
while True:
    time.sleep(60)
    print(f'Server running... Process {{jax.process_index() if hasattr(jax, \"process_index\") else 0}}')
" &

echo "Deployment script completed"
"""

        script_path = "/tmp/deploy_model.sh"
        with open(script_path, 'w') as f:
            f.write(deploy_script)

        try:
            # Copy and execute deployment script
            scp_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "scp",
                script_path, f"{tpu_name}:",
                f"--zone={self.zone}",
                f"--project={self.project_id}",
            ]

            if multi_host:
                scp_cmd.append("--worker=all")

            subprocess.run(scp_cmd, check=True)

            ssh_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "ssh", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                "--command=chmod +x deploy_model.sh && ./deploy_model.sh",
            ]

            if multi_host:
                ssh_cmd.append("--worker=all")

            subprocess.run(ssh_cmd, check=True)

            print("✅ Model deployed successfully")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to deploy model: {e}")
            return False
        finally:
            if os.path.exists(script_path):
                os.remove(script_path)

    def check_tpu_status(self, tpu_name: str) -> Dict:
        """Check TPU status and health."""

        try:
            cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "describe", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                "--format=json",
            ]

            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            import json
            status_data = json.loads(result.stdout)

            status = {
                "name": status_data.get("name", "unknown"),
                "state": status_data.get("state", "unknown"),
                "health": status_data.get("health", "unknown"),
                "accelerator_type": status_data.get("acceleratorType", "unknown"),
                "runtime_version": status_data.get("runtimeVersion", "unknown"),
            }

            print(f"TPU Status: {tpu_name}")
            for key, value in status.items():
                print(f"  {key}: {value}")

            return status

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to get TPU status: {e.stderr}")
            return {}

    def cleanup_tpu(self, tpu_name: str, force: bool = False) -> bool:
        """Clean up TPU resources."""

        print(f"Cleaning up TPU: {tpu_name}")

        if not force:
            response = input(f"Are you sure you want to delete {tpu_name}? [y/N]: ")
            if response.lower() != 'y':
                print("Cleanup cancelled")
                return False

        try:
            # Stop TPU first
            stop_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "stop", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
            ]
            subprocess.run(stop_cmd, check=True)
            print("TPU stopped")

            # Delete TPU
            delete_cmd = [
                "gcloud", "compute", "tpus", "tpu-vm", "delete", tpu_name,
                f"--zone={self.zone}",
                f"--project={self.project_id}",
                "--quiet",
            ]
            subprocess.run(delete_cmd, check=True)

            # Try to delete queued resource if it exists
            try:
                queued_delete_cmd = [
                    "gcloud", "compute", "tpus", "queued-resources", "delete", f"{tpu_name}-queued",
                    f"--zone={self.zone}",
                    f"--project={self.project_id}",
                    "--quiet",
                ]
                subprocess.run(queued_delete_cmd, check=True)
            except:
                pass  # Queued resource might not exist

            print("✅ TPU cleanup completed")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to cleanup TPU: {e.stderr}")
            return False


def deployment_examples():
    """Show deployment examples for different scenarios."""

    print("TPU Deployment Examples")
    print("=" * 40)

    # Check if project ID is set
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        print("❌ Please set GOOGLE_CLOUD_PROJECT environment variable")
        return

    manager = TPUDeploymentManager(project_id)

    print("\n1. Single-Host TPU Deployment (≤8 chips)")
    print("-" * 50)

    example_single_host = """
# Create single-host TPU
manager.create_single_host_tpu(
    tpu_name="inference-v5e-8",
    accelerator_type="v5litepod-8",
    preemptible=True  # 70% cost savings
)

# Install dependencies
manager.install_dependencies("inference-v5e-8")

# Deploy model
manager.deploy_model(
    tpu_name="inference-v5e-8",
    model_path="/path/to/llama-7b"
)
"""
    print(example_single_host)

    print("\n2. Multi-Host TPU Deployment (16+ chips)")
    print("-" * 50)

    example_multi_host = """
# Create multi-host TPU slice
manager.create_multi_host_tpu(
    tpu_name="inference-v5e-32",
    accelerator_type="v5litepod-32",
    use_queued_resource=True
)

# Install on all hosts
manager.install_dependencies("inference-v5e-32", multi_host=True)

# Deploy model across hosts
manager.deploy_model(
    tpu_name="inference-v5e-32",
    model_path="/path/to/llama2-70b",
    multi_host=True
)
"""
    print(example_multi_host)

    print("\n3. Cost-Optimized Deployment")
    print("-" * 50)

    cost_example = """
# Use preemptible instances for development
manager.create_single_host_tpu(
    tpu_name="dev-tpu",
    accelerator_type="v5litepod-8",
    preemptible=True
)

# Use smaller TPU types when possible
manager.create_single_host_tpu(
    tpu_name="small-inference",
    accelerator_type="v5litepod-4",  # Smaller, cheaper
    preemptible=True
)
"""
    print(cost_example)


def interactive_deployment():
    """Interactive deployment wizard."""

    print("\nTPU Deployment Wizard")
    print("=" * 30)

    # Get project ID
    project_id = input("Enter your Google Cloud Project ID: ").strip()
    if not project_id:
        print("❌ Project ID is required")
        return

    # Get zone
    zone = input("Enter zone [us-east5-a]: ").strip() or "us-east5-a"

    manager = TPUDeploymentManager(project_id, zone)

    # Get TPU name
    tpu_name = input("Enter TPU name: ").strip()
    if not tpu_name:
        print("❌ TPU name is required")
        return

    # Get deployment type
    print("\nSelect deployment type:")
    print("1. Single-host (≤8 chips, good for models ≤13B)")
    print("2. Multi-host (16+ chips, required for models >30B)")

    choice = input("Enter choice [1]: ").strip() or "1"

    if choice == "1":
        # Single-host deployment
        print("\nSingle-host TPU types:")
        print("1. v5litepod-4 (~$4/hr, 4 chips)")
        print("2. v5litepod-8 (~$8/hr, 8 chips)")
        print("3. v6e-8 (~$12/hr, 8 chips, latest)")

        tpu_choice = input("Enter TPU type [2]: ").strip() or "2"

        tpu_types = {
            "1": "v5litepod-4",
            "2": "v5litepod-8",
            "3": "v6e-8",
        }

        accelerator_type = tpu_types.get(tpu_choice, "v5litepod-8")

        # Preemptible option
        preemptible_choice = input("Use preemptible (70% cost savings)? [y/N]: ").strip()
        preemptible = preemptible_choice.lower() == 'y'

        # Create TPU
        print(f"\nCreating TPU {tpu_name}...")
        if manager.create_single_host_tpu(tpu_name, accelerator_type, preemptible):
            print("✅ TPU created successfully!")

            # Install dependencies
            install_choice = input("Install dependencies now? [y/N]: ").strip()
            if install_choice.lower() == 'y':
                manager.install_dependencies(tpu_name)

            # Model deployment
            model_path = input("Enter model path (or press Enter to skip): ").strip()
            if model_path:
                manager.deploy_model(tpu_name, model_path)

    elif choice == "2":
        # Multi-host deployment
        print("\nMulti-host TPU types:")
        print("1. v5litepod-16 (~$16/hr, 16 chips)")
        print("2. v5litepod-32 (~$32/hr, 32 chips)")
        print("3. v6e-32 (~$48/hr, 32 chips, latest)")

        tpu_choice = input("Enter TPU type [1]: ").strip() or "1"

        tpu_types = {
            "1": "v5litepod-16",
            "2": "v5litepod-32",
            "3": "v6e-32",
        }

        accelerator_type = tpu_types.get(tpu_choice, "v5litepod-16")

        # Create multi-host TPU
        print(f"\nCreating multi-host TPU {tpu_name}...")
        if manager.create_multi_host_tpu(tpu_name, accelerator_type):
            print("✅ Multi-host TPU created successfully!")

            print("\n📋 Next steps:")
            print("1. Wait for TPU to be ready (if using queued resource)")
            print("2. Run installation: manager.install_dependencies('{tpu_name}', multi_host=True)")
            print("3. Deploy model: manager.deploy_model('{tpu_name}', '/path/to/model', multi_host=True)")

    print(f"\n✅ Deployment wizard completed!")
    print(f"Check TPU status with: gcloud compute tpus tpu-vm describe {tpu_name} --zone={zone}")


def main():
    """Main function for TPU deployment examples."""

    print("JAX Inference Engine - TPU Deployment")
    print("=" * 50)

    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "examples":
            deployment_examples()
        elif command == "interactive":
            interactive_deployment()
        elif command == "help":
            print("Available commands:")
            print("  examples    - Show deployment examples")
            print("  interactive - Interactive deployment wizard")
            print("  help        - Show this help")
        else:
            print(f"Unknown command: {command}")
            print("Use 'help' to see available commands")
    else:
        print("Usage: python tpu_deployment.py <command>")
        print("\nCommands:")
        print("  examples    - Show deployment examples")
        print("  interactive - Interactive deployment wizard")
        print("  help        - Show help")


if __name__ == "__main__":
    main()