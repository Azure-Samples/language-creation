variable "rg_name" {
	type    = string
	default = "v-javari-rg"
}

variable "location" {
	type    = string
	default = "brazilsouth"
}

variable "environment" {
	type    = string
	default = "dev"
}

variable "key_vault_name" {
	type    = string
	default = "v-javari-kv"
}

variable "subscription_id" {
	type    = string
	default = null
}

variable "acr_name" {
	type    = string
	default = "vjavariacr"
}

variable "aks_cluster_name" {
	type    = string
	default = "v-javari-aks"
}

variable "aks_kubernetes_version" {
	type    = string
	default = "1.33.2"
}

variable "aks_user_assigned_identity_id" {
	type    = string
	default = ""
}

variable "enable_aks_mesh_internal" {
	type    = bool
	default = false
}

variable "enable_aks_mesh_external" {
	type    = bool
	default = false
}

variable "openai_account_name" {
	type    = string
	default = "v-javari-openai"
}

variable "openai_custom_domain" {
	type    = string
	default = "openai-v-javari"
}

variable "openai_deploy_account" {
	type    = bool
	default = true
}

variable "openai_restore" {
	type    = bool
	default = false
}

variable "openai_model_deployment" {
	type    = string
	default = "v-javari-4o"
}

variable "openai_model_name" {
	type    = string
	default = "gpt-4o"
}

variable "openai_model_version" {
	type    = string
	default = "2024-11-20"
}

variable "openai_capacity" {
	type    = number
	default = 80
}

variable "speech_account_name" {
	type    = string
	default = "v-javari-speech"
}

variable "speech_custom_domain" {
	type    = string
	default = "speech-valejavari"
}

variable "speech_deploy_account" {
	type    = bool
	default = true
}

variable "speech_restore" {
	type    = bool
	default = false
}

variable "search_service_name" {
	type    = string
	default = "vjavarisearch"
}
