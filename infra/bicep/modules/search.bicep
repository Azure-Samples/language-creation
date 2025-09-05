param searchServiceName string
param location string
param environment string
param keyVaultReference string
param subscriptionId string

resource searchService 'Microsoft.Search/searchServices@2025-05-01' = {
  name: searchServiceName
  location: location
  tags: {
    project: 'ValeJavari'
    environment: environment
    keyVaultReference: keyVaultReference
    subscriptionId: subscriptionId
  }
  sku: {
    name: 'standard'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'Default'
    computeType: 'Default'
    publicNetworkAccess: 'Enabled'
    networkRuleSet: {
      ipRules: []
      bypass: 'None'
    }
    encryptionWithCmk: {
      enforcement: 'Unspecified'
    }
    disableLocalAuth: false
    authOptions: {
      apiKeyOnly: {}
    }
    semanticSearch: 'disabled'
  }
}
output searchServiceId string = searchService.id
output searchServiceNameOut string = searchService.name
output searchServiceEndpoint string = 'https://${searchService.name}.search.windows.net'
