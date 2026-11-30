# -------------------------------------------------------------
# IAM Role and Instance Profile for EC2
# Allows EC2 to read secrets from AWS SSM Parameter Store securely
# -------------------------------------------------------------

resource "aws_iam_role" "kisanmitra_ec2_role" {
  name = "kisanmitra-ec2-ssm-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
      }
    ]
  })

  tags = {
    Name        = "kisanmitra-ec2-role"
    Environment = var.environment
  }
}

resource "aws_iam_policy" "kisanmitra_ssm_policy" {
  name        = "kisanmitra-ssm-read-policy"
  description = "Allows EC2 instance to read KisanMitra application secrets from AWS SSM Parameter Store"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "ssm:GetParameter",
          "ssm:GetParameters",
          "ssm:GetParametersByPath"
        ]
        Resource = "arn:aws:ssm:${var.aws_region}:*:parameter${var.ssm_parameter_prefix}*"
      },
      {
        Effect = "Allow"
        Action = [
          "kms:Decrypt"
        ]
        Resource = "*"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ssm_attach" {
  role       = aws_iam_role.kisanmitra_ec2_role.name
  policy_arn = aws_iam_policy.kisanmitra_ssm_policy.arn
}

# Attach standard AWS managed policy for SSM agent (allows remote session management without SSH if desired)
resource "aws_iam_role_policy_attachment" "ssm_core_attach" {
  role       = aws_iam_role.kisanmitra_ec2_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "kisanmitra_instance_profile" {
  name = "kisanmitra-ec2-instance-profile"
  role = aws_iam_role.kisanmitra_ec2_role.name
}
