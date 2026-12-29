terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.30"
    }
  }
}

variable "project_id" {
  description = "Google Cloud project ID hosting the Executive Assistant agent."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run and Vertex AI Agent Engine."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run service name."
  type        = string
  default     = "executive-assistant-agent"
}

variable "container_image" {
  description = "Container image URI built from the root Dockerfile."
  type        = string
  default     = "us-central1-docker.pkg.dev/your-gcp-project-id/agents/executive-assistant-agent:latest"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_service_account" "assistant_sa" {
  account_id   = "${var.service_name}-sa"
  display_name = "Executive Assistant Agent Service Account"
}

locals {
  agent_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/secretmanager.secretAccessor",
    "roles/dlp.user",
  ])
}

resource "google_project_iam_member" "assistant_permissions" {
  for_each = local.agent_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.assistant_sa.email}"
}

resource "google_secret_manager_secret" "session_db_url" {
  secret_id = "${var.service_name}-session-db-url"

  replication {
    auto {}
  }
}

resource "google_storage_bucket" "assistant_artifacts" {
  name                        = "${var.project_id}-${var.service_name}-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
}

resource "google_cloud_run_v2_service" "assistant_service" {
  name     = var.service_name
  location = var.region

  template {
    service_account = google_service_account.assistant_sa.email

    containers {
      image = var.container_image

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "ENABLE_CLOUD_TRACE"
        value = "true"
      }
      env {
        name  = "ENABLE_CLOUD_DLP"
        value = "true"
      }
      env {
        name  = "SECRET_MANAGER_ENABLED"
        value = "true"
      }
      env {
        name = "SESSION_DB_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.session_db_url.secret_id
            version = "latest"
          }
        }
      }
    }
  }
}

output "service_account_email" {
  description = "Least-privilege service account assigned to the Executive Assistant."
  value       = google_service_account.assistant_sa.email
}

output "cloud_run_service_uri" {
  description = "Deployed Cloud Run service URI."
  value       = google_cloud_run_v2_service.assistant_service.uri
}
