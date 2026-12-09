package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
)

type Config struct {
	PrometheusURL string
	OllamaURL     string
	OllamaModel   string
	Namespaces    []string
	CheckInterval time.Duration
}

type OllamaRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
	Stream bool   `json:"stream"`
}

type OllamaResponse struct {
	Response string `json:"response"`
}

type ActionSuggestion struct {
	Action string `json:"action"`
	Reason string `json:"reason"`
}

var (
	config    Config
	clientset *kubernetes.Clientset
)

func init() {
	promURL := os.Getenv("PROMETHEUS_URL")
	if promURL == "" {
		promURL = "http://prometheus-stack-kube-prom-prometheus.monitoring:9090"
	}
	ollamaURL := os.Getenv("OLLAMA_URL")
	if ollamaURL == "" {
		ollamaURL = "http://ollama.ai-services:11434"
	}
	model := os.Getenv("OLLAMA_MODEL")
	if model == "" {
		model = "qwen:0.5b"
	}
	namespacesStr := os.Getenv("NAMESPACES_TO_WATCH")
	if namespacesStr == "" {
		namespacesStr = "test-apps"
	}
	intervalStr := os.Getenv("CHECK_INTERVAL")
	interval := 30 * time.Second
	if intervalStr != "" {
		if d, err := time.ParseDuration(intervalStr); err == nil {
			interval = d
		}
	}

	config = Config{
		PrometheusURL: promURL,
		OllamaURL:     ollamaURL,
		OllamaModel:   model,
		Namespaces:    strings.Split(namespacesStr, ","),
		CheckInterval: interval,
	}

	// 创建 Kubernetes clientset
	k8sConfig, err := rest.InClusterConfig()
	if err != nil {
		log.Fatalf("无法加载集群内配置: %v", err)
	}
	clientset, err = kubernetes.NewForConfig(k8sConfig)
	if err != nil {
		log.Fatalf("无法创建 Kubernetes client: %v", err)
	}
}

func main() {
	log.Printf("SRE Agent 启动，配置: %+v", config)
	for {
		checkAndRepair()
		time.Sleep(config.CheckInterval)
	}
}

func checkAndRepair() {
	for _, ns := range config.Namespaces {
		log.Printf("检查命名空间 %s", ns)

		// 通过 Prometheus 发现未就绪的 Pod
		unhealthyPods, err := getUnreadyPodsFromPrometheus(ns)
		if err != nil {
			log.Printf("查询 Prometheus 失败: %v", err)
			continue
		}

		if len(unhealthyPods) == 0 {
			log.Printf("命名空间 %s 无未就绪 Pod", ns)
			continue
		}

		for _, podName := range unhealthyPods {
			log.Printf("发现未就绪 Pod: %s/%s", ns, podName)

			// 收集事件和日志
			events := getPodEvents(ns, podName)
			logs := getPodLogs(ns, podName)

			// 构造 Prompt 发送给 Ollama
			prompt := fmt.Sprintf(`你是一个 Kubernetes SRE 专家。以下是一个未就绪 Pod 的信息：
命名空间: %s
Pod 名称: %s
最近事件: %s
最后日志: %s
请分析原因，并以 JSON 格式返回建议的操作。可能的操作有：restart_pod（重启 Pod）、ignore（忽略）。
输出格式: {"action": "操作", "reason": "简短原因"}
请只输出一个 JSON 对象，不要包含其他任何文本或解释。`, ns, podName, events, logs)

			suggestion := callOllama(prompt)
			log.Printf("Ollama 建议: %+v", suggestion)

			// 判断是否应该重启
			if shouldRestart(suggestion.Action) {
				log.Printf("执行重启 Pod: %s/%s", ns, podName)
				err := deletePod(ns, podName)
				if err != nil {
					log.Printf("删除 Pod 失败: %v", err)
				}
			} else {
				log.Printf("忽略 Pod %s，原因: %s", podName, suggestion.Reason)
			}
		}
	}
}

// 判断动作是否表示需要重启 Pod
func shouldRestart(action string) bool {
	if action == "" {
		return false
	}
	// 调试日志
	log.Printf("检查动作: %q", action)
	// 直接检查是否包含关键词
	return strings.Contains(action, "重启") ||
		strings.Contains(action, "restart") ||
		strings.Contains(action, "reboot")
}

// 使用 PromQL 查询未就绪的 Pod (kube_pod_status_ready{condition="true"} == 0)
func getUnreadyPodsFromPrometheus(namespace string) ([]string, error) {
	query := fmt.Sprintf(`kube_pod_status_ready{namespace="%s",condition="true"} == 0`, namespace)
	req, err := http.NewRequest("GET", fmt.Sprintf("%s/api/v1/query", config.PrometheusURL), nil)
	if err != nil {
		return nil, err
	}
	q := req.URL.Query()
	q.Add("query", query)
	req.URL.RawQuery = q.Encode()

	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("Prometheus 返回非 200 状态码: %d, body: %s", resp.StatusCode, string(body))
	}

	var result struct {
		Status string `json:"status"`
		Data   struct {
			Result []struct {
				Metric struct {
					Pod string `json:"pod"`
				} `json:"metric"`
				Value []interface{} `json:"value"`
			} `json:"result"`
		} `json:"data"`
	}

	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		// 如果解析失败，读取 body 用于调试
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("解析 Prometheus 响应失败: %v, body: %s", err, string(body))
	}

	if result.Status != "success" {
		return nil, fmt.Errorf("Prometheus 返回非 success 状态: %s", result.Status)
	}

	var pods []string
	for _, r := range result.Data.Result {
		if r.Metric.Pod != "" {
			pods = append(pods, r.Metric.Pod)
		}
	}
	return pods, nil
}

func getPodEvents(namespace, podName string) string {
	events, err := clientset.CoreV1().Events(namespace).List(context.TODO(), metav1.ListOptions{
		FieldSelector: fmt.Sprintf("involvedObject.name=%s", podName),
	})
	if err != nil {
		return fmt.Sprintf("获取事件失败: %v", err)
	}
	var lines []string
	for i, e := range events.Items {
		if i >= 5 { // 只取最近5条
			break
		}
		lines = append(lines, fmt.Sprintf("%s: %s", e.Reason, e.Message))
	}
	return strings.Join(lines, "\n")
}

func getPodLogs(namespace, podName string) string {
	logOptions := &corev1.PodLogOptions{
		TailLines: int64Ptr(20),
	}
	req := clientset.CoreV1().Pods(namespace).GetLogs(podName, logOptions)
	logs, err := req.Stream(context.TODO())
	if err != nil {
		return fmt.Sprintf("获取日志失败: %v", err)
	}
	defer logs.Close()

	buf := new(strings.Builder)
	_, err = io.Copy(buf, logs)
	if err != nil {
		return fmt.Sprintf("读取日志失败: %v", err)
	}
	return buf.String()
}

func int64Ptr(i int64) *int64 { return &i }

func callOllama(prompt string) ActionSuggestion {
	reqBody := OllamaRequest{
		Model:  config.OllamaModel,
		Prompt: prompt,
		Stream: false,
	}
	jsonData, _ := json.Marshal(reqBody)
	resp, err := http.Post(config.OllamaURL+"/api/generate", "application/json", bytes.NewReader(jsonData))
	if err != nil {
		log.Printf("调用 Ollama 失败: %v", err)
		return ActionSuggestion{Action: "unknown", Reason: "Ollama 调用失败"}
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	var ollamaResp OllamaResponse
	if err := json.Unmarshal(body, &ollamaResp); err != nil {
		log.Printf("解析 Ollama 响应失败: %v, body: %s", err, string(body))
		return ActionSuggestion{Action: "unknown", Reason: "响应解析失败"}
	}

	// 尝试按行分割，对每一行尝试解析 JSON
	lines := strings.Split(ollamaResp.Response, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var suggestion ActionSuggestion
		if err := json.Unmarshal([]byte(line), &suggestion); err == nil {
			return suggestion
		}
	}

	// 如果按行失败，尝试原逻辑提取第一个 JSON 对象
	start := strings.Index(ollamaResp.Response, "{")
	end := strings.LastIndex(ollamaResp.Response, "}")
	if start != -1 && end != -1 && end > start {
		jsonStr := ollamaResp.Response[start : end+1]
		var suggestion ActionSuggestion
		if err := json.Unmarshal([]byte(jsonStr), &suggestion); err == nil {
			return suggestion
		}
		log.Printf("提取的 JSON 解析失败: %v, 原始响应: %s", err, ollamaResp.Response)
	} else {
		log.Printf("未找到 JSON 对象，原始响应: %s", ollamaResp.Response)
	}

	return ActionSuggestion{Action: "unknown", Reason: ollamaResp.Response}
}

func deletePod(namespace, podName string) error {
	return clientset.CoreV1().Pods(namespace).Delete(context.TODO(), podName, metav1.DeleteOptions{})
}

//TIP See GoLand help at <a href="https://www.jetbrains.com/help/go/">jetbrains.com/help/go/</a>.
// Also, you can try interactive lessons for GoLand by selecting 'Help | Learn IDE Features' from the main menu.
