targetScope = 'resourceGroup'

param workspaceName string

param location string

param environment string

param tags object = {}

param friendlyName string = workspaceName

param workspaceDescription string = ''

@allowed([
  'Default'
  'FeatureStore'
  'Hub'
  'Project'
])
param kind string = 'Default'

@allowed([
  'Basic'
  'Enterprise'
])
param sku string = 'Basic'

@allowed([
  'SystemAssigned'
  'UserAssigned'
  'SystemAssigned,UserAssigned'
])
param identityType string = 'SystemAssigned'

param storageAccountId string

param keyVaultId string

param logAnalyticsResourceId string

param applicationInsightsName string

param applicationInsightsLocation string = location

param containerRegistryId string = ''

@allowed([
  'accessKey'
  'identity'
])
param systemDatastoresAuthMode string = 'accessKey'

param managedNetwork object = {
  isolationMode: 'Disabled'
}

param provisionNetworkNow bool = false

@allowed([
  'Enabled'
  'Disabled'
])
param publicNetworkAccess string = 'Enabled'

param primaryUserAssignedIdentityResourceId string = ''

param capabilityHostName string = ''

param delegateSubnetId string = ''

param privateEndpointName string = ''

param privateEndpointSubnetId string = ''

@allowed([
  'AutoApproval'
  'ManualApproval'
  'None'
])
param privateEndpointConnectionMode string = 'None'

param privateEndpointTags object = {}

var normalizedTags = union(tags, {
  environment: environment
})

var normalizedSystemDatastoresAuthMode = toLower(systemDatastoresAuthMode)
var includeSystemDatastoresAuthMode = normalizedSystemDatastoresAuthMode != 'accesskey'
var createCapabilityHost = !empty(capabilityHostName) && !empty(delegateSubnetId)
var createPrivateEndpoint = !empty(privateEndpointName) && !empty(privateEndpointSubnetId) && privateEndpointConnectionMode != 'None'
var includeUserAssignedIdentity = (identityType == 'UserAssigned' || identityType == 'SystemAssigned,UserAssigned') && !empty(primaryUserAssignedIdentityResourceId)

resource applicationInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: applicationInsightsName
  location: applicationInsightsLocation
  tags: normalizedTags
  kind: 'web'
  properties: {
    Application_Type: 'web'
    Request_Source: 'AzureMLWorkspaceDeployment'
    WorkspaceResourceId: logAnalyticsResourceId
  }
}

resource workspace 'Microsoft.MachineLearningServices/workspaces@2024-10-01-preview' = {
  name: workspaceName
  location: location
  tags: normalizedTags
  sku: {
    name: sku
  }
  kind: kind
  identity: {
    type: identityType
    userAssignedIdentities: includeUserAssignedIdentity ? {
      '${primaryUserAssignedIdentityResourceId}': {}
    } : null
  }
  properties: {
    friendlyName: friendlyName
    description: workspaceDescription
    storageAccount: storageAccountId
    keyVault: keyVaultId
    applicationInsights: applicationInsights.id
    containerRegistry: empty(containerRegistryId) ? null : containerRegistryId
  primaryUserAssignedIdentity: includeUserAssignedIdentity ? primaryUserAssignedIdentityResourceId : null
    systemDatastoresAuthMode: includeSystemDatastoresAuthMode ? systemDatastoresAuthMode : null
    managedNetwork: managedNetwork
    provisionNetworkNow: provisionNetworkNow
    publicNetworkAccess: publicNetworkAccess
  }
}

resource capabilityHost 'Microsoft.MachineLearningServices/workspaces/capabilityHosts@2024-10-01-preview' = if (createCapabilityHost) {
  name: capabilityHostName
  parent: workspace
  properties: {
    customerSubnet: delegateSubnetId
  }
}

var privateLinkConnections = [
  {
    name: '${workspace.name}-default'
    properties: {
      privateLinkServiceId: workspace.id
      groupIds: [
        'amlworkspace'
      ]
    }
  }
]

resource privateEndpoint 'Microsoft.Network/privateEndpoints@2021-05-01' = if (createPrivateEndpoint) {
  name: privateEndpointName
  location: location
  tags: union(normalizedTags, privateEndpointTags)
  properties: {
    subnet: {
      id: privateEndpointSubnetId
    }
    privateLinkServiceConnections: privateEndpointConnectionMode == 'AutoApproval' ? privateLinkConnections : null
    manualPrivateLinkServiceConnections: privateEndpointConnectionMode == 'ManualApproval' ? privateLinkConnections : null
  }
}

output workspaceId string = workspace.id
output workspaceName string = workspace.name
output applicationInsightsId string = applicationInsights.id
