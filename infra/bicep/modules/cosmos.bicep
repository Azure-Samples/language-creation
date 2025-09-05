targetScope = 'resourceGroup'

@description('The name of the Cosmos DB account.')
param cosmosDbName string

@description('The location for the Cosmos DB account.')
param location string

@description('The resource group location (used for failover settings).')
param resourceGroupLocation string

@description('Keyvault secret for the Log Analytics Workspace.')
param keyVaultReference string

@description('Environment indicator to adjust address space accordingly')
param environment string

@description('Subscription Id for resource references')
param subscriptionId string = subscription().subscriptionId

@minValue(400)
@description('Throughput (RU/s) to assign to the SQL database. Minimum 400. Adjust as needed.')
param sqlThroughput int = 1000

@description('If true, enable autoscale (max RU). If false, use manual throughput specified by sqlThroughput.')
param sqlUseAutoscale bool = false

@minValue(1000)
@description('Max RU/s for autoscale when sqlUseAutoscale is true.')
param sqlMaxThroughput int = 4000

resource cosmosDb 'Microsoft.DocumentDB/databaseAccounts@2021-04-15' = {
  name: cosmosDbName
  location: location
  kind: 'GlobalDocumentDB'
  properties: {
    databaseAccountOfferType: 'Standard'
    locations: [
      {
        locationName: resourceGroupLocation
        failoverPriority: 0
      }
    ]
    isVirtualNetworkFilterEnabled: true
  }
  tags: {
    project: 'JavariVale'
    environment: environment
    keyVaultReference: keyVaultReference
    subscriptionId: subscriptionId
  }
}

// Add a SQL database called 'transcriptions' and three containers using parent syntax
resource transcriptionsDb 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases@2021-04-15' = {
  parent: cosmosDb
  name: 'transcriptions'
  properties: {
    resource: {
      id: 'transcriptions'
    }
    options: sqlUseAutoscale ? {
      autoscaleSettings: {
        maxThroughput: sqlMaxThroughput
      }
    } : {
      throughput: sqlThroughput
    }
  }
}

resource originalTexts 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2021-04-15' = {
  parent: transcriptionsDb
  name: 'originalTexts'
  properties: {
    resource: {
      id: 'originalTexts'
      partitionKey: {
        paths: [
          '/partitionKey'
        ]
        kind: 'Hash'
      }
    }
    options: {}
  }
}

resource mayuruna 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2021-04-15' = {
  parent: transcriptionsDb
  name: 'Mayuruna'
  properties: {
    resource: {
      id: 'Mayuruna'
      partitionKey: {
        paths: [
          '/partitionKey'
        ]
        kind: 'Hash'
      }
    }
    options: {}
  }
}

resource matis 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2021-04-15' = {
  parent: transcriptionsDb
  name: 'Matis'
  properties: {
    resource: {
      id: 'Matis'
      partitionKey: {
        paths: [
          '/partitionKey'
        ]
        kind: 'Hash'
      }
    }
    options: {}
  }
}

output cosmosDbId string = cosmosDb.id

// Outputs for the new resources
output transcriptionsDbId string = transcriptionsDb.id
output originalTextsContainerId string = originalTexts.id
output mayurunaContainerId string = mayuruna.id
output matisContainerId string = matis.id
