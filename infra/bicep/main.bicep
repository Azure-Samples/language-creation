//-----------------------------------------------
// main.bicep  – subscription‑scope entry point
//-----------------------------------------------
targetScope = 'subscription'

/*───────────────────────────
   1. Core deployment inputs
───────────────────────────*/
@minLength(1)
@maxLength(64)
param rgName string = 'v-javari-rg'

@allowed(['eastus', 'eastus2', 'westus', 'westus2', 'westcentralus', 'northeurope', 'francecentral', 'switzerlandnorth', 'switzerlandwest', 'uksouth', 'australiaeast', 'eastasia', 'southeastasia', 'centralindia', 'jioindiawest', 'japanwest', 'koreacentral', 'brazilsouth'])
param location string = 'brazilsouth'

@allowed([ 'dev', 'test', 'prod' ])
param environment string = 'dev'

param keyVaultName string = 'v-javari-kv'
param subscriptionId string = subscription().subscriptionId

/* ACR settings */
@minLength(5)
@maxLength(50)
param acrName string = 'vjavariacr'

// AKS cluster settings
@minLength(1)
param aksClusterName string = 'v-javari-aks'
param aksKubernetesVersion string = '1.33.2'

@description('User assigned identity resourceId used by AKS kubelet/agentpool (optional)')
param aksUserAssignedIdentityResourceId string = ''

@description('Enable internal Istio gateway')
param enableAksServiceMeshInternal bool = false

@description('Enable external Istio gateway')
param enableAksServiceMeshExternal bool = false

/*--------- OpenAI ---------*/
param openAiAccountName       string = 'v-javari-openai'
param openAiCustomDomain      string = 'openai-v-javari'
param deployOpenAiAccount     bool   = true
param openAiRestore           bool   = false
param openAiModelDeployment   string = 'v-javari-4o'

@allowed([ 'gpt-5', 'gpt-4.1', 'gpt-4o', 'gpt-4o-mini' ])
param openAiModelName         string = 'gpt-4o'
param openAiModelVersion      string = '2024-11-20'
param openAiCapacity          int    = 80

/*--------- Speech ---------*/
param speechAccountName       string = 'v-javari-speech'
param speechCustomDomain      string = 'speech-valejavari'
param deploySpeechAccount     bool   = true
param speechRestore           bool   = false

var speechSubdomain = '${speechCustomDomain}-${uniqueString(subscription().subscriptionId)}'


resource javariRG 'Microsoft.Resources/resourceGroups@2021-04-01' = {
  name: rgName
  location: location
}

resource keyVault 'Microsoft.KeyVault/vaults@2021-06-01-preview' existing = {
  scope: javariRG
  name: keyVaultName
}

module vnetModule './modules/vnet.bicep' = {
  name: 'deployVnet'
  scope: javariRG
  params: {
    location: location
    envType: environment
    keyVaultReference: keyVault.name
  }
}

/*──────── Log Analytics ────────*/
module logAnalyticsModule './modules/loga.bicep' = {
  name: 'deployLogAnalytics'
  scope: javariRG
  params: {
    workspaceName: 'v-javari-loganalytics'
    location: location
    retentionInDays: 30
    environment: environment
    keyVaultReference: keyVault.name
    subscriptionId: subscriptionId
  }
}

/*──────── ACR ────────*/
module acrModule './modules/acr.bicep' = {
  name: 'deployContainerRegistry'
  scope: javariRG
  params: {
    location: location
    environment: environment
    keyVaultReference: keyVault.name
    subscriptionId: subscriptionId
    acrName: acrName
    sku: 'Standard'
  }
}

/*──────── Cosmos DB (unchanged) ────────*/
module cosmosDbModule './modules/cosmos.bicep' = {
  name: 'deployCosmosDb'
  scope: javariRG
  params: {
    cosmosDbName: 'v-javari-cosmosdb'
    location: location
    resourceGroupLocation: javariRG.location
    environment: environment
    keyVaultReference: keyVault.name
    subscriptionId: subscriptionId
  }
}

module searchModule './modules/search.bicep' = {
  name: 'deploySearchService'
  scope: javariRG
  params: {
    searchServiceName: 'vjavarisearch'
    location: location
    environment: environment
    keyVaultReference: keyVault.name
    subscriptionId: subscriptionId
  }
}

/*──────── AKS cluster ────────*/
module aksModule './modules/aks.bicep' = {
  name: 'deployAksCluster'
  scope: javariRG
  params: {
    location: location
    envType: environment
    clusterName: aksClusterName
    kubernetesVersion: aksKubernetesVersion
    workspaces_logAnalyticsWorkspaceResourceId: logAnalyticsModule.outputs.workspaceId
    userAssignedIdentities_contractor_aks_agentpool_externalid: aksUserAssignedIdentityResourceId
    acrName: acrName
    enableServiceMeshInternal: enableAksServiceMeshInternal
    enableServiceMeshExternal: enableAksServiceMeshExternal
  }
  dependsOn: [ acrModule, vnetModule ]
}

// =================================================================
// Module: Azure Static Web App (enforces HTTPS and CORS policies)
// =================================================================
module staticWebApp './modules/staticwapp.bicep' = {
  name: 'deployStaticWebApp'
  scope: javariRG
  params: {
    location: 'eastus2'
    repositoryUrl: 'https://github.com/Azure-Samples/contractor.git'
    environment: environment
    keyVaultReference: keyVault.name
  }
}

// ===================================================================================
// Module: Azure Blob Storage Account (enforces HTTPS-only and uses private endpoints)
// ===================================================================================
module storageAccount './modules/blob.bicep' = {
  name: 'deployStorageAccount'
  scope: javariRG
  params: {
    location: location
    environment: environment
    keyVaultReference: keyVault.name
    subscriptionId: subscriptionId
  }
}

module azureMlWorkspace './modules/azureml.bicep' = {
  name: 'deployAzureMlWorkspace'
  scope: javariRG
  params: {
    workspaceName: 'v-javari-ml'
    location: location
    environment: environment
    tags: {
      project: 'ValeJavari'
      keyVaultReference: keyVault.name
      subscriptionId: subscriptionId
    }
    friendlyName: 'Vale Javari Machine Learning'
    workspaceDescription: 'Central workspace for Vale Javari fine-tuning workloads.'
    storageAccountId: storageAccount.outputs.storageAccountId
    keyVaultId: keyVault.id
    logAnalyticsResourceId: logAnalyticsModule.outputs.workspaceId
    applicationInsightsName: 'v-javari-ml-ai'
    applicationInsightsLocation: location
    containerRegistryId: acrModule.outputs.acrId
  }
}

module openAiModule './modules/aoai.bicep' = {
  name: 'deployAzureOpenAI'
  scope: javariRG
  params: {
    aiServiceAccountName: openAiAccountName
    deployAccount: deployOpenAiAccount
    restore: openAiRestore
    location: location
    customSubDomainName: openAiCustomDomain
    subnetId: vnetModule.outputs.containerAppsSubnetId
    modelDeploymentName: openAiModelDeployment
    modelName: openAiModelName
    modelVersion: openAiModelVersion
    capacity: openAiCapacity
    tags: { project: 'ValeJavari', environment: environment }
  }
}

module speechModule './modules/speech.bicep' = {
  name: 'deploySpeech'
  scope: javariRG
  params: {
    speechAccountName: speechAccountName
    deployAccount: deploySpeechAccount
    restore: speechRestore
    location: location
    customSubDomainName: speechSubdomain
    subnetId: vnetModule.outputs.openAiSubnetId
    tags: { project: 'ValeJavari', environment: environment }
  }
}
