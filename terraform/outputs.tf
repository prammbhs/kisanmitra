output "instance_id" {
  description = "ID of the EC2 instance"
  value       = aws_instance.kisanmitra_server.id
}

output "instance_public_ip" {
  description = "Public IP address of the EC2 server"
  value       = aws_instance.kisanmitra_server.public_ip
}

output "instance_public_dns" {
  description = "Public DNS of the EC2 server"
  value       = aws_instance.kisanmitra_server.public_dns
}

output "ebs_volume_id" {
  description = "Existing EBS Volume ID attached"
  value       = data.aws_ebs_volume.existing_chroma.id
}

output "ebs_availability_zone" {
  description = "Availability zone of the attached EBS volume"
  value       = data.aws_ebs_volume.existing_chroma.availability_zone
}

output "rag_api_endpoint" {
  description = "FastAPI endpoint URL"
  value       = "http://${aws_instance.kisanmitra_server.public_ip}:8080"
}

output "nagios_dashboard_endpoint" {
  description = "Nagios Core Monitoring Web UI URL"
  value       = "http://${aws_instance.kisanmitra_server.public_ip}:8085"
}
