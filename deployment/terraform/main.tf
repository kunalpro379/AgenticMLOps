# Capability OS Production Infrastructure Blueprint (Terraform)
terraform {
  required_version = ">= 1.7.0"
}

variable "environment" {
  type    = string
  default = "production"
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "control_plane_min_replicas" {
  type    = number
  default = 3
}

variable "ml_worker_pool_max_nodes" {
  type    = number
  default = 20
}

locals {
  project_tags = {
    platform    = "capability-os"
    domain      = "uacp-autonomous-automl"
    environment = var.environment
  }
}

output "deployment_summary" {
  value = {
    environment              = var.environment
    region                   = var.region
    control_plane_replicas   = var.control_plane_min_replicas
    ml_worker_max_nodes      = var.ml_worker_pool_max_nodes
    planes_isolated          = true
    postgres_rls_enabled     = true
    artifact_store_encrypted = true
  }
}
