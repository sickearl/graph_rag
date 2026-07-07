# Sample documentation for ingestion testing

## Authentication

This section covers authentication strategies.

### OIDC Configuration

OpenID Connect (OIDC) is configured via the `AddAuthentication` method in
`Startup.cs`. You must register the authority and client id.

```csharp
services.AddAuthentication()
    .AddOpenIdConnect(options =>
    {
        options.Authority = "https://login.example.com";
        options.ClientId = "my-client-id";
    });
```

See [JWT validation](#jwt-validation) for token verification details.

### JWT Validation

JSON Web Tokens are validated using the `JwtBearer` handler. Configure the
audience and signing key in `appsettings.json`.

For more on deployment, see [Deployment](deployment.md).

## Authorization

Authorization policies can be applied at the controller or action level using
the `[Authorize]` attribute. Policies are defined in `Startup.ConfigureServices`.
