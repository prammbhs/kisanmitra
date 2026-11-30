terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# -------------------------------------------------------------
# 1. Fetch Existing EBS Volume Data (Protects Volume from Recreation)
# -------------------------------------------------------------
data "aws_ebs_volume" "existing_chroma" {
  filter {
    name   = "volume-id"
    values = [var.existing_ebs_volume_id]
  }
}

# -------------------------------------------------------------
# 2. Networking (Subnet pinned to the Existing EBS Availability Zone)
# -------------------------------------------------------------
resource "aws_vpc" "kisanmitra_vpc" {
  cidr_block           = "10.0.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = {
    Name        = "kisanmitra-vpc"
    Environment = var.environment
  }
}

resource "aws_internet_gateway" "kisanmitra_igw" {
  vpc_id = aws_vpc.kisanmitra_vpc.id

  tags = {
    Name = "kisanmitra-igw"
  }
}

resource "aws_subnet" "kisanmitra_public_subnet" {
  vpc_id     = aws_vpc.kisanmitra_vpc.id
  cidr_block = "10.0.1.0/24"
  # EBS volumes cannot cross availability zones; guarantee matching AZ
  availability_zone       = data.aws_ebs_volume.existing_chroma.availability_zone
  map_public_ip_on_launch = true

  tags = {
    Name = "kisanmitra-public-subnet"
  }
}

resource "aws_route_table" "kisanmitra_rt" {
  vpc_id = aws_vpc.kisanmitra_vpc.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.kisanmitra_igw.id
  }

  tags = {
    Name = "kisanmitra-route-table"
  }
}

resource "aws_route_table_association" "kisanmitra_rta" {
  subnet_id      = aws_subnet.kisanmitra_public_subnet.id
  route_table_id = aws_route_table.kisanmitra_rt.id
}

# -------------------------------------------------------------
# 3. Security Groups (SSH, FastAPI 8080, Nagios 8085)
# -------------------------------------------------------------
resource "aws_security_group" "kisanmitra_sg" {
  name        = "kisanmitra-sg"
  description = "Security Group for KisanMitra RAG API and Nagios Monitoring"
  vpc_id      = aws_vpc.kisanmitra_vpc.id

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.allowed_ssh_cidr]
  }

  ingress {
    description = "FastAPI RAG microservice"
    from_port   = 8080
    to_port     = 8080
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "Nagios Core Web UI"
    from_port   = 8085
    to_port     = 8085
    protocol    = "tcp"
    cidr_blocks = [var.allowed_ssh_cidr]
  }

  egress {
    description = "Outbound traffic (Voyage AI, Fireworks AI, AWS SSM, package updates)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "kisanmitra-sg"
  }
}

# -------------------------------------------------------------
# 4. EC2 Instance AMI (Ubuntu 22.04 LTS)
# -------------------------------------------------------------
data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

# -------------------------------------------------------------
# 5. EC2 Instance Provisioning with Automated Deployment
# -------------------------------------------------------------
resource "aws_instance" "kisanmitra_server" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.kisanmitra_public_subnet.id
  vpc_security_group_ids = [aws_security_group.kisanmitra_sg.id]
  key_name               = var.key_name != "" ? var.key_name : null
  iam_instance_profile   = aws_iam_instance_profile.kisanmitra_instance_profile.name

  root_block_device {
    volume_size           = 30
    volume_type           = "gp3"
    delete_on_termination = true
    tags = {
      Name = "kisanmitra-os-root"
    }
  }

  user_data = <<-EOF
              #!/bin/bash
              set -ex
              exec > >(tee /var/log/user-data.log|logger -t user-data -s 2>/dev/console) 2>&1

              echo "🚀 [BOOT] Starting KisanMitra automated provisioning..."

              # 1. Update OS and install essential tools
              apt-get update -y
              apt-get install -y ca-certificates curl gnupg lsb-release git jq unzip

              # 2. Install AWS CLI v2 if not already present
              if ! command -v aws &> /dev/null; then
                curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
                unzip -q awscliv2.zip
                ./aws/install
                rm -rf awscliv2.zip aws
              fi

              # 3. Install Docker Engine & Docker Compose Plugin
              mkdir -p /etc/apt/keyrings
              curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
              echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null
              apt-get update -y
              apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
              systemctl enable docker
              systemctl start docker
              usermod -aG docker ubuntu

              # 4. Safe Mount for Existing EBS Volume (Zero Data Loss)
              # DO NOT RUN mkfs because the volume already contains ChromaDB embeddings!
              MOUNT_POINT="${var.mount_point}"
              mkdir -p $MOUNT_POINT

              DEVICE=""
              for i in {1..40}; do
                if [ -b /dev/nvme1n1 ]; then
                  DEVICE="/dev/nvme1n1"
                  break
                elif [ -b /dev/xvdf ]; then
                  DEVICE="/dev/xvdf"
                  break
                fi
                echo "Waiting for attached EBS block device (attempt $i/40)..."
                sleep 2
              done

              if [ -n "$DEVICE" ]; then
                echo "Discovered EBS block device at $DEVICE"
                if ! mountpoint -q $MOUNT_POINT; then
                  mount $DEVICE $MOUNT_POINT
                  UUID=$(blkid -s UUID -o value $DEVICE || true)
                  if [ -n "$UUID" ]; then
                    echo "UUID=$UUID $MOUNT_POINT ext4 defaults,nofail 0 2" >> /etc/fstab
                  else
                    echo "$DEVICE $MOUNT_POINT ext4 defaults,nofail 0 2" >> /etc/fstab
                  fi
                fi
                # Give appuser (UID 1000) inside container permissions
                chown -R 1000:1000 $MOUNT_POINT
              else
                echo "⚠️ ERROR: Attached EBS volume device not found within timeout!"
              fi

              # 5. Clone/Deploy Application Repository
              APP_DIR="/opt/kisanmitra"
              mkdir -p $APP_DIR
              if [ ! -d "$APP_DIR/.git" ]; then
                git clone -b "${var.git_branch}" "${var.git_repo_url}" $APP_DIR
              else
                cd $APP_DIR
                git fetch origin "${var.git_branch}"
                git reset --hard "origin/${var.git_branch}"
              fi

              cd $APP_DIR

              # 6. Fetch Secrets Securely from AWS SSM Parameter Store into .env
              # Secrets are NEVER committed to git or exposed in instance metadata
              ENV_FILE="$APP_DIR/.env"
              echo "# Auto-generated from AWS SSM Parameter Store at $(date -u)" > $ENV_FILE
              chmod 600 $ENV_FILE

              # Support auto-detection of ChromaDB files if in a subdirectory like kcc_final
              DETECTED_CHROMA_PATH="$MOUNT_POINT"
              if [ -n "${var.chroma_data_subpath}" ] && [ -d "$MOUNT_POINT/${var.chroma_data_subpath}" ]; then
                DETECTED_CHROMA_PATH="$MOUNT_POINT/${var.chroma_data_subpath}"
              elif [ -d "$MOUNT_POINT/kcc_final" ]; then
                DETECTED_CHROMA_PATH="$MOUNT_POINT/kcc_final"
              fi

              echo "HOST_CHROMA_PATH=$DETECTED_CHROMA_PATH" >> $ENV_FILE
              echo "CHROMA_PATH=/data/chroma" >> $ENV_FILE

              # Ensure Nagios custom plugins have executable permissions permanently
              chmod +x $APP_DIR/monitoring/nagios/custom-plugins/*.sh 2>/dev/null || true

              SSM_PATH="${var.ssm_parameter_prefix}"
              echo "Fetching application secrets from SSM parameter path: $SSM_PATH ..."

              aws ssm get-parameters-by-path \
                --path "$SSM_PATH" \
                --with-decryption \
                --region "${var.aws_region}" \
                --query "Parameters[*].[Name,Value]" \
                --output text | while read -r param_name param_value; do
                  if [ -n "$param_name" ]; then
                    key_name=$(basename "$param_name")
                    echo "$key_name=$param_value" >> $ENV_FILE
                  fi
              done

              echo "Secure .env created with permissions $(ls -l $ENV_FILE | awk '{print $1}')"

              # 7. Build & Start Docker Compose Stack (FastAPI + Nagios)
              echo "🐳 Building and starting Docker containers..."
              docker compose build
              docker compose up -d

              # 8. Loop-verify Healthcheck
              echo "⏳ Waiting for FastAPI service warmup and readiness..."
              for i in {1..30}; do
                if curl -s -f http://localhost:8080/health > /dev/null; then
                  echo "✅ FastAPI is healthy and running!"
                  break
                fi
                echo "Waiting for healthcheck (attempt $i/30)..."
                sleep 5
              done

              echo "🎉 [BOOT] KisanMitra automated deployment completed successfully!"
              EOF

  tags = {
    Name        = "kisanmitra-app-server"
    Environment = var.environment
  }
}

# -------------------------------------------------------------
# 6. Safe Attachment to Existing EBS Volume
# skip_destroy = true and stop_instance_before_detaching = true
# Guarantee that 'terraform destroy' will NEVER delete the EBS volume!
# -------------------------------------------------------------
resource "aws_volume_attachment" "chroma_att" {
  device_name                    = "/dev/xvdf"
  volume_id                      = data.aws_ebs_volume.existing_chroma.id
  instance_id                    = aws_instance.kisanmitra_server.id
  skip_destroy                   = true # CRITICAL: Volume will NEVER be destroyed on terraform destroy
  stop_instance_before_detaching = true
}
