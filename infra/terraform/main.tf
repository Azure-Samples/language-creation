# Resource Group
resource "azurerm_resource_group" "rg" {
  name     = var.rg_name
  location = var.location
}

# Log Analytics Workspace
resource "azurerm_log_analytics_workspace" "law" {
  name                = "v-javari-loganalytics"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  retention_in_days   = 30
  tags = {
    project           = "valejavari"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
    subscriptionId    = coalesce(var.subscription_id, "")
  }
}

# Patch Log Analytics to disable public network access for ingestion/query (not exposed in azurerm)
resource "azapi_update_resource" "law_public_access" {
  type        = "Microsoft.OperationalInsights/workspaces@2020-08-01"
  resource_id = azurerm_log_analytics_workspace.law.id
  body = {
    properties = {
      publicNetworkAccessForIngestion = "Disabled"
      publicNetworkAccessForQuery     = "Disabled"
    }
  }
}

# ACR
resource "azurerm_container_registry" "acr" {
  name                = var.acr_name
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "Standard"
  admin_enabled       = false
  identity {
    type = "SystemAssigned"
  }
  tags = {
    project           = "valejavari"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
    subscriptionId    = coalesce(var.subscription_id, "")
  }
}

# VNet, NSGs, and subnets
resource "azurerm_network_security_group" "mgmt" {
  name                = "mgmt-nsg"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  security_rule {
    name                       = "Allow-SSH"
    priority                   = 1000
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = 22
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }
  tags = {
    environment       = var.environment
    keyVaultReference = var.key_vault_name
  }
}

resource "azurerm_network_security_group" "data" {
  name                = "data-nsg"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  security_rule {
    name                       = "Allow-AppTraffic"
    priority                   = 1000
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = 443
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }
  tags = {
    environment       = var.environment
    keyVaultReference = var.key_vault_name
  }
}

resource "azurerm_virtual_network" "vnet" {
  name                = "valejavari-vnet"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  address_space       = ["10.0.0.0/22"]
  tags = {
    environment       = var.environment
    keyVaultReference = var.key_vault_name
  }
}

resource "azurerm_subnet" "management" {
  name                 = "management"
  resource_group_name  = azurerm_resource_group.rg.name
  virtual_network_name = azurerm_virtual_network.vnet.name
  address_prefixes     = ["10.0.0.0/23"]
  service_endpoints    = [
    "Microsoft.CognitiveServices",
    "Microsoft.ContainerRegistry"
  ]
}

resource "azurerm_subnet_network_security_group_association" "management" {
  subnet_id                 = azurerm_subnet.management.id
  network_security_group_id = azurerm_network_security_group.mgmt.id
}

resource "azurerm_subnet" "data" {
  name                 = "data"
  resource_group_name  = azurerm_resource_group.rg.name
  virtual_network_name = azurerm_virtual_network.vnet.name
  address_prefixes     = ["10.0.2.0/24"]
  service_endpoints    = ["Microsoft.CognitiveServices"]
}

resource "azurerm_subnet_network_security_group_association" "data" {
  subnet_id                 = azurerm_subnet.data.id
  network_security_group_id = azurerm_network_security_group.data.id
}

output container_apps_subnet_id {
  value = azurerm_subnet.management.id
}

output openai_subnet_id {
  value = azurerm_subnet.data.id
}

# Azure AI Search Service
resource "azapi_resource" "search" {
  type      = "Microsoft.Search/searchServices@2025-05-01"
  name      = var.search_service_name
  location  = azurerm_resource_group.rg.location
  parent_id = azurerm_resource_group.rg.id
  tags = {
    project           = "ValeJavari"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
    subscriptionId    = coalesce(var.subscription_id, "")
  }
  body = {
    sku = { name = "standard" }
    properties = {
      replicaCount        = 1
      partitionCount      = 1
      hostingMode         = "default"
      computeType         = "Default"
      publicNetworkAccess = "Enabled"
      networkRuleSet      = { ipRules = [], bypass = "None" }
      encryptionWithCmk   = { enforcement = "Unspecified" }
      disableLocalAuth    = false
      authOptions         = { apiKeyOnly = {} }
      semanticSearch      = "disabled"
    }
  }
}

# Storage Account and Private Endpoint (blob)
resource "azurerm_storage_account" "sa" {
  name                     = "valejavaristorageacct"
  location                 = azurerm_resource_group.rg.location
  resource_group_name      = azurerm_resource_group.rg.name
  account_tier             = "Standard"
  account_replication_type = "LRS"
  account_kind             = "StorageV2"
  access_tier              = "Hot"
  https_traffic_only_enabled = true
  tags = {
    project           = "valejavari"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
    subscriptionId    = coalesce(var.subscription_id, "")
  }
}

resource "azurerm_private_endpoint" "blob_pe" {
  name                = "valejavaristorageacct-pe"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  subnet_id           = azurerm_subnet.data.id
  private_service_connection {
    name                           = "blobConnection"
    private_connection_resource_id = azurerm_storage_account.sa.id
    subresource_names              = ["blob"]
    is_manual_connection           = false
  }
}

# Cosmos DB Account + SQL database and containers
resource "azurerm_cosmosdb_account" "cosmos" {
  name                = "v-javari-cosmosdb"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  offer_type          = "Standard"
  kind                = "GlobalDocumentDB"
  is_virtual_network_filter_enabled = true
  consistency_policy {
    consistency_level = "Session"
  }
  geo_location {
    location          = azurerm_resource_group.rg.location
    failover_priority = 0
  }
  tags = {
    project           = "JavariVale"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
    subscriptionId    = coalesce(var.subscription_id, "")
  }
}

resource "azurerm_cosmosdb_sql_database" "transcriptions" {
  name                = "transcriptions"
  resource_group_name = azurerm_resource_group.rg.name
  account_name        = azurerm_cosmosdb_account.cosmos.name
  throughput          = 1000
}

resource "azurerm_cosmosdb_sql_container" "originalTexts" {
  name                = "originalTexts"
  resource_group_name = azurerm_resource_group.rg.name
  account_name        = azurerm_cosmosdb_account.cosmos.name
  database_name       = azurerm_cosmosdb_sql_database.transcriptions.name
  partition_key_paths   = ["/partitionKey"]
  partition_key_version = 2
}

resource "azurerm_cosmosdb_sql_container" "mayuruna" {
  name                = "Mayuruna"
  resource_group_name = azurerm_resource_group.rg.name
  account_name        = azurerm_cosmosdb_account.cosmos.name
  database_name       = azurerm_cosmosdb_sql_database.transcriptions.name
  partition_key_paths   = ["/partitionKey"]
  partition_key_version = 2
}

resource "azurerm_cosmosdb_sql_container" "matis" {
  name                = "Matis"
  resource_group_name = azurerm_resource_group.rg.name
  account_name        = azurerm_cosmosdb_account.cosmos.name
  database_name       = azurerm_cosmosdb_sql_database.transcriptions.name
  partition_key_paths   = ["/partitionKey"]
  partition_key_version = 2
}

# Static Web App
resource "azapi_resource" "swa" {
  type      = "Microsoft.Web/staticSites@2022-03-01"
  name      = "valejavari-staticweb"
  location  = "eastus2"
  parent_id = azurerm_resource_group.rg.id
  tags = {
    project           = "valejavari"
    environment       = var.environment
    keyVaultReference = var.key_vault_name
  }
  body = {
    sku = { name = "Standard", tier = "Standard" }
    properties = {
      repositoryUrl = "https://github.com/Azure-Samples/contractor.git"
      branch        = "main"
      buildProperties = {
        appLocation         = "app"
        apiLocation         = "api"
        appArtifactLocation = "build"
      }
    }
  }
}

# Azure OpenAI (AI Services) account and deployments via azapi
resource "azapi_resource" "openai" {
  type      = "Microsoft.CognitiveServices/accounts@2024-10-01"
  name      = var.openai_account_name
  location  = azurerm_resource_group.rg.location
  parent_id = azurerm_resource_group.rg.id
  tags = { project = "ValeJavari", environment = var.environment }
  body = {
    identity = { type = "SystemAssigned" }
    kind     = "AIServices"
    sku      = { name = "S0" }
    properties = {
      customSubDomainName = var.openai_custom_domain
      restore             = var.openai_restore
      publicNetworkAccess = "Disabled"
      networkAcls = {
        defaultAction       = "Deny"
        virtualNetworkRules = [ { id = azurerm_subnet.data.id, ignoreMissingVnetServiceEndpoint = false } ]
      }
    }
  }
  count = var.openai_deploy_account ? 1 : 0
}

resource "azapi_resource" "openai_deployment" {
  type      = "Microsoft.CognitiveServices/accounts/deployments@2024-10-01"
  name      = var.openai_model_deployment
  parent_id = azapi_resource.openai[0].id
  body = {
    sku = { name = "GlobalStandard", capacity = var.openai_capacity }
    properties = {
      model = {
        format  = "OpenAI"
        name    = var.openai_model_name
        version = var.openai_model_version
      }
    }
  }
  count = var.openai_deploy_account ? 1 : 0
}

# Defender for AI settings
resource "azapi_resource" "openai_defender" {
  type      = "Microsoft.CognitiveServices/accounts/defenderForAISettings@2025-06-01"
  name      = "Default"
  parent_id = azapi_resource.openai[0].id
  body = {
    properties = { state = "Disabled" }
  }
  count = var.openai_deploy_account ? 1 : 0
}

# Custom RAI Policy
resource "azapi_resource" "openai_rai_policy" {
  type      = "Microsoft.CognitiveServices/accounts/raiPolicies@2025-06-01"
  name      = "CustomPolicyV1"
  parent_id = azapi_resource.openai[0].id
  body = {
    properties = {
      mode = "Blocking"
      contentFilters = [
        { name = "Hate", severityThreshold = "Low", blocking = true, enabled = true, source = "Prompt" },
        { name = "Hate", severityThreshold = "Low", blocking = true, enabled = true, source = "Completion" },
        { name = "Sexual", severityThreshold = "Low", blocking = true, enabled = true, source = "Prompt" },
        { name = "Sexual", severityThreshold = "Low", blocking = true, enabled = true, source = "Completion" },
        { name = "Violence", severityThreshold = "Low", blocking = true, enabled = true, source = "Prompt" },
        { name = "Violence", severityThreshold = "Low", blocking = true, enabled = true, source = "Completion" },
        { name = "Selfharm", severityThreshold = "Low", blocking = true, enabled = true, source = "Prompt" },
        { name = "Selfharm", severityThreshold = "Low", blocking = true, enabled = true, source = "Completion" },
        { name = "Jailbreak", blocking = true, enabled = true, source = "Prompt" },
        { name = "Protected Material Text", blocking = true, enabled = true, source = "Completion" },
        { name = "Protected Material Code", blocking = false, enabled = true, source = "Completion" }
      ]
    }
  }
  count = var.openai_deploy_account ? 1 : 0
}

# Additional model deployments with RAI policy reference
resource "azapi_resource" "openai_chat4o" {
  type      = "Microsoft.CognitiveServices/accounts/deployments@2025-06-01"
  name      = "chat-4o"
  parent_id = azapi_resource.openai[0].id
  body = {
    sku = { name = "GlobalStandard", capacity = 450 }
    properties = {
      model = { format = "OpenAI", name = "gpt-4o", version = "2024-11-20" }
      versionUpgradeOption = "OnceNewDefaultVersionAvailable"
      currentCapacity      = 450
      raiPolicyName        = "CustomPolicyV1"
    }
  }
  count = var.openai_deploy_account ? 1 : 0
}

resource "azapi_resource" "openai_embeddings_small" {
  type      = "Microsoft.CognitiveServices/accounts/deployments@2025-06-01"
  name      = "text-embedding-3-small"
  parent_id = azapi_resource.openai[0].id
  body = {
    sku = { name = "GlobalStandard", capacity = 150 }
    properties = {
      model = { format = "OpenAI", name = "text-embedding-3-small", version = "1" }
      versionUpgradeOption = "NoAutoUpgrade"
      currentCapacity      = 150
      raiPolicyName        = "CustomPolicyV1"
    }
  }
  count = var.openai_deploy_account ? 1 : 0
}

# Speech Service via azapi
locals {
  speech_subdomain = "${var.speech_custom_domain}-${substr(md5(coalesce(var.subscription_id, "")), 0, 6)}"
}

resource "azapi_resource" "speech" {
  type      = "Microsoft.CognitiveServices/accounts@2024-10-01"
  name      = var.speech_account_name
  location  = azurerm_resource_group.rg.location
  parent_id = azurerm_resource_group.rg.id
  tags = { project = "ValeJavari", environment = var.environment }
  body = {
    identity = { type = "SystemAssigned" }
    kind     = "SpeechServices"
    sku      = { name = "S0" }
    properties = {
      customSubDomainName = local.speech_subdomain
      apiProperties       = { subnet = { id = azurerm_subnet.data.id } }
      restore             = var.speech_restore
      publicNetworkAccess = "Disabled"
      networkAcls         = { defaultAction = "Deny", virtualNetworkRules = [ { id = azurerm_subnet.data.id, ignoreMissingVnetServiceEndpoint = false } ] }
    }
  }
  count = var.speech_deploy_account ? 1 : 0
}

# AKS Cluster (simplified matching of Bicep)
resource "azurerm_kubernetes_cluster" "aks" {
  name                = var.aks_cluster_name
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  dns_prefix          = "${var.aks_cluster_name}-dns"
  kubernetes_version  = var.aks_kubernetes_version

  sku_tier = "Standard"

  identity {
    type = "SystemAssigned"
  }

  default_node_pool {
    name                 = "agentpool"
    vm_size              = "Standard_D8ds_v5"
  auto_scaling_enabled = true
    min_count            = 1
    max_count            = 5
    os_disk_size_gb      = 300
    os_disk_type         = "Ephemeral"
    max_pods             = 110
    type                 = "VirtualMachineScaleSets"
    zones                = ["1", "2", "3"]
    orchestrator_version = var.aks_kubernetes_version
    node_public_ip_enabled = false
    os_sku               = "Ubuntu"
    vnet_subnet_id       = azurerm_subnet.management.id
  }

  oms_agent {
    log_analytics_workspace_id = azurerm_log_analytics_workspace.law.id
  }

  azure_active_directory_role_based_access_control {
    azure_rbac_enabled     = true
    tenant_id              = data.azurerm_client_config.current.tenant_id
    admin_group_object_ids = []
  }

  network_profile {
    network_plugin      = "azure"
    network_plugin_mode = "overlay"
    load_balancer_sku   = "standard"
    load_balancer_profile {
      managed_outbound_ip_count = 1
    }
    pod_cidr       = "10.244.0.0/16"
    service_cidr   = "10.0.0.0/16"
    dns_service_ip = "10.0.0.10"
    outbound_type  = "loadBalancer"
    pod_cidrs      = ["10.244.0.0/16"]
    service_cidrs  = ["10.0.0.0/16"]
    ip_versions    = ["IPv4"]
  }

  oidc_issuer_enabled = true

  tags = {
    project     = "valejavari"
    environment = var.environment
  }
}

data "azurerm_client_config" "current" {}

# Grant AcrPull to AKS system identity
resource "azurerm_role_assignment" "acr_pull" {
  scope                = azurerm_container_registry.acr.id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_kubernetes_cluster.aks.kubelet_identity[0].object_id
}
