import Combine
import Foundation
import HuggingFace

struct CachedModel: Codable, Identifiable, Hashable {
    let repoID: String
    let revision: String

    var id: String { repoID }
}

@MainActor
final class ModelStore: ObservableObject {
    @Published var repository = "mlx-community/LFM2.5-1.2B-Instruct-4bit@dee2f8a2786e6648bb644a7ca40652842490034b"
    @Published private(set) var models: [CachedModel] = []
    @Published var selectedModelID: String?
    @Published var prompt = "Briefly explain why unified memory is useful for machine learning."
    @Published private(set) var output = ""
    @Published private(set) var status = "Ready"
    @Published private(set) var downloadProgress: Double?
    @Published private(set) var isDownloading = false
    @Published private(set) var isGenerating = false

    private let cache: HubCache
    private let hub: HubClient
    private var engine: OiKitInferenceEngine?
    private var loadedSnapshotPath: String?
    private var loadedModelLoadSeconds: TimeInterval?
    private static let recordsKey = "cachedModels"

    init() {
        let fileManager = FileManager.default
        let applicationSupport = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let huggingFaceDirectory = applicationSupport.appendingPathComponent("huggingface", isDirectory: true)
        let cacheRoot = huggingFaceDirectory.appendingPathComponent("hub", isDirectory: true)

        try? fileManager.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        var excludedDirectory = huggingFaceDirectory
        try? excludedDirectory.setResourceValues(resourceValues)

        let cache = HubCache(cacheDirectory: cacheRoot)
        self.cache = cache
        self.hub = HubClient(cache: cache)
        restoreModels()
    }

    var selectedModel: CachedModel? {
        models.first { $0.id == selectedModelID }
    }

    func download() async {
        guard !isDownloading, !isGenerating else { return }
        let requested = repository.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let pin = requested.wholeMatch(of: /([a-zA-Z0-9_][a-zA-Z0-9._-]*\/[a-zA-Z0-9_][a-zA-Z0-9._-]*)@([0-9a-fA-F]{40})/),
              let repoID = Repo.ID(rawValue: String(pin.1))
        else {
            status = "Enter owner/model@commit using the full 40-character commit SHA"
            return
        }

        isDownloading = true
        downloadProgress = nil
        status = "Reading repository…"
        defer {
            isDownloading = false
            downloadProgress = nil
        }

        do {
            let model = CachedModel(repoID: repoID.rawValue, revision: pin.2.lowercased())
            let snapshot = try await hub.downloadSnapshot(
                of: repoID, revision: model.revision,
                matching: ["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"]
            ) { progress in
                self.downloadProgress = progress.fractionCompleted
                self.status = "Downloading \(Int(progress.fractionCompleted * 100))%"
            }
            guard snapshot.lastPathComponent == model.revision, isUsable(model) else {
                throw CocoaError(.fileReadCorruptFile, userInfo: [
                    NSLocalizedDescriptionKey: "The requested snapshot must contain config.json and SafeTensors weights"
                ])
            }
            models.removeAll { $0.repoID == model.repoID }
            models.append(model)
            models.sort { $0.repoID.localizedCaseInsensitiveCompare($1.repoID) == .orderedAscending }
            selectedModelID = model.id
            saveModels()
            status = "Cached \(requested)"
        } catch {
            status = "Download failed: \(error.localizedDescription)"
        }
    }

    func delete(_ model: CachedModel) {
        guard !isDownloading, !isGenerating else { return }
        let snapshotPath = snapshotURL(for: model).path
        if loadedSnapshotPath == snapshotPath {
            engine = nil
            loadedSnapshotPath = nil
            loadedModelLoadSeconds = nil
        }
        if let repoID = Repo.ID(rawValue: model.repoID) {
            try? FileManager.default.removeItem(at: cache.repoDirectory(repo: repoID, kind: .model))
        }
        models.removeAll { $0.id == model.id }
        if selectedModelID == model.id {
            selectedModelID = models.first?.id
        }
        saveModels()
        status = "Removed \(model.repoID)"
    }

    func generate() async {
        guard !isGenerating, !isDownloading else { return }
        guard let selectedModel else {
            status = "Download and select a model first"
            return
        }
        let submittedPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !submittedPrompt.isEmpty else {
            status = "Enter a prompt"
            return
        }

        isGenerating = true
        output = ""
        defer { isGenerating = false }
        do {
            let snapshotURL = snapshotURL(for: selectedModel)
            if engine == nil || loadedSnapshotPath != snapshotURL.path {
                status = "Loading \(selectedModel.repoID)…"
                let loadStartedAt = ProcessInfo.processInfo.systemUptime
                engine = try await OiKitInferenceEngine.load(modelAt: snapshotURL)
                loadedModelLoadSeconds = ProcessInfo.processInfo.systemUptime - loadStartedAt
                loadedSnapshotPath = snapshotURL.path
            }
            status = "Generating…"
            guard let engine else { return }
            let stats = try await engine.generate(prompt: submittedPrompt) { [weak self] fragment in
                Task { @MainActor in
                    self?.output.append(fragment)
                }
            }
            status = Self.finishedStatus(loadSeconds: loadedModelLoadSeconds, stats: stats)
        } catch {
            output = error.localizedDescription
            status = "Generation failed"
            engine = nil
            loadedSnapshotPath = nil
            loadedModelLoadSeconds = nil
        }
    }

    private static func finishedStatus(
        loadSeconds: TimeInterval?,
        stats: OiKitInferenceGenerationStats
    ) -> String {
        let load = loadSeconds.map { String(format: "%.2fs", $0) } ?? "—"
        let ttft = stats.generatedTokens > 0
            ? String(format: "%.2fs", stats.timeToFirstToken)
            : "—"
        let throughput = stats.tokensPerSecond > 0
            ? String(format: "%.1f tok/s", stats.tokensPerSecond)
            : "—"
        return "Finished • load \(load) • TTFT \(ttft) • \(throughput)"
    }

    private func snapshotURL(for model: CachedModel) -> URL {
        guard let repoID = Repo.ID(rawValue: model.repoID) else {
            return cache.cacheDirectory.appendingPathComponent("invalid-model")
        }
        return cache.snapshotsDirectory(repo: repoID, kind: .model)
            .appendingPathComponent(model.revision, isDirectory: true)
    }

    private func restoreModels() {
        var restored: [String: CachedModel] = [:]
        if let data = UserDefaults.standard.data(forKey: Self.recordsKey),
           let decoded = try? JSONDecoder().decode([CachedModel].self, from: data)
        {
            for model in decoded where isUsable(model) {
                restored[model.repoID] = model
            }
        }

        for model in discoverModels() where restored[model.repoID] == nil {
            restored[model.repoID] = model
        }

        models = restored.values.sorted {
            $0.repoID.localizedCaseInsensitiveCompare($1.repoID) == .orderedAscending
        }
        selectedModelID = models.first?.id
        saveModels()
    }

    private func discoverModels() -> [CachedModel] {
        let fileManager = FileManager.default
        guard let repoDirectories = try? fileManager.contentsOfDirectory(
            at: cache.cacheDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }

        return repoDirectories.compactMap { repoDirectory in
            guard let repoID = Self.repoID(fromCacheDirectoryName: repoDirectory.lastPathComponent),
                  let parsedRepoID = Repo.ID(rawValue: repoID),
                  let revision = newestUsableRevision(for: parsedRepoID)
            else { return nil }
            return CachedModel(repoID: repoID, revision: revision)
        }
    }

    private func newestUsableRevision(for repoID: Repo.ID) -> String? {
        let snapshotsDirectory = cache.snapshotsDirectory(repo: repoID, kind: .model)
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .contentModificationDateKey]
        guard let snapshots = try? FileManager.default.contentsOfDirectory(
            at: snapshotsDirectory,
            includingPropertiesForKeys: Array(keys),
            options: [.skipsHiddenFiles]
        ) else { return nil }

        return snapshots
            .filter {
                let model = CachedModel(repoID: repoID.description, revision: $0.lastPathComponent)
                return isUsable(model)
            }
            .sorted {
                let lhs = try? $0.resourceValues(forKeys: keys).contentModificationDate
                let rhs = try? $1.resourceValues(forKeys: keys).contentModificationDate
                return (lhs ?? .distantPast) > (rhs ?? .distantPast)
            }
            .first?
            .lastPathComponent
    }

    private func isUsable(_ model: CachedModel) -> Bool {
        let snapshot = snapshotURL(for: model)
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: snapshot.appendingPathComponent("config.json").path),
              let enumerator = fileManager.enumerator(
                  at: snapshot,
                  includingPropertiesForKeys: nil,
                  options: [.skipsHiddenFiles]
              )
        else { return false }
        return enumerator.contains { item in
            (item as? URL)?.pathExtension.lowercased() == "safetensors"
        }
    }

    private func saveModels() {
        guard let data = try? JSONEncoder().encode(models) else { return }
        UserDefaults.standard.set(data, forKey: Self.recordsKey)
    }

    private static func repoID(fromCacheDirectoryName name: String) -> String? {
        let prefix = "models--"
        guard name.hasPrefix(prefix) else { return nil }
        let encoded = String(name.dropFirst(prefix.count))
        guard let separator = encoded.range(of: "--") else { return nil }
        return String(encoded[..<separator.lowerBound]) + "/" + String(encoded[separator.upperBound...])
    }
}
