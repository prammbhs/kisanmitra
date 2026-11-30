variable "aws_region" {
  description = "AWS region for resources"
  type        = string
  default     = "ap-south-1"
}

variable "existing_ebs_volume_id" {
  description = "Existing EBS Volume ID containing the pre-embedded 1.54M ChromaDB vector embeddings (e.g., vol-0123456789abcdef0)"
  type        = string
}

variable "instance_type" {
  description = "EC2 instance size (t3.medium or t3.large recommended for 1.54M vectors)"
  type        = string
  default     = "t3.medium"
}

variable "key_name" {
  description = "Name of the existing AWS SSH Key Pair to access the EC2 instance"
  type        = string
  default     = ""
}

variable "allowed_ssh_cidr" {
  description = "CIDR block permitted to connect via SSH"
  type        = string
  default     = "0.0.0.0/0"
}

variable "mount_point" {
  description = "Mount directory on the host where the EBS block device will be mounted"
  type        = string
  default     = "/mnt/chroma"
}

variable "chroma_data_subpath" {
  description = "Subdirectory inside the mounted EBS volume where ChromaDB SQLite and index files reside"
  type        = string
  default     = ""
}

variable "environment" {
  description = "Environment tag (e.g. production, staging)"
  type        = string
  default     = "production"
}

variable "git_repo_url" {
  description = "Git repository URL to clone and deploy"
  type        = string
  default     = "https://github.com/prammbhs/kisanmitra.git"
}

variable "git_branch" {
  description = "Git branch to deploy"
  type        = string
  default     = "main"
}

variable "ssm_parameter_prefix" {
  description = "AWS SSM Parameter Store prefix where secrets are stored"
  type        = string
  default     = "/kisanmitra/production"
}
