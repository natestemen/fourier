import Fourier.SegmentedScan

/-!
# One sorted pass serves every target at a fixed band

All requests are shifted by the same signed integer. Thus if one has
the sources in coordinate order, the shifted requests are a second
already ordered run. A local guard checks the coarser parent condition
after a scan keyed only by the source box. Its payload is a vector of
p+1 signed power moments.
-/

namespace Fourier.Fmm
open FiniteExterior Finset Segmented

namespace Band
variable {d : ℕ} (b : Band d)

def source (y : ℕ) : ℤ := b.index y
def request (x : ℕ) := b.source x - b.offset

def enabled (x : ℕ) :=
  let i := b.index x / 2
  let j := (b.request x).toNat / 2
  decide (i < j+2 ∧ j < i+2)

theorem source_mono : Monotone b.source :=
  fun _ _ h => Int.ofNat_le.mpr (Nat.div_le_div_right h)

theorem request_mono : Monotone b.request :=
  fun _ _ h => (sub_le_sub (b.source_mono h) le_rfl)

theorem link_iff (x y : ℕ) :
    b.Link x y ↔ b.enabled x ∧ b.source y = b.request x := by
  have eq : (b.index x:ℤ) - b.index y = b.offset ↔ b.source y = b.request x := by
    unfold request source
    omega
  rw [Link,eq]
  by_cases e : b.source y = b.request x
  · rw [enabled,←e,source,Int.toNat_natCast,Far,box_next,box_next]
    simp [index,not_or]
  · simp [e]

end Band

namespace Shared
variable {X Y : Type*} (x : X → ℕ) (y : Y → ℕ) (a : Plan) (b : Band a.d)

abbrev Node (X Y : Type*) := X ⊕ Y
abbrev Label (X Y : Type*) := Node X Y ⊕ Node X Y

def source (i : Node X Y) := b.source (Evaluator.point x y i)
def request (i : Node X Y) := b.request (Evaluator.point x y i)

def powers (i : Node X Y) (r : Fin (a.p+1)) :=
  Evaluator.charge i * b.localOffset (Evaluator.point x y i) ^ r.val

def key := keys (source x y a b) (request x y a b)
def value : Label X Y → Fin (a.p+1) → ℤ := payload (powers x y a b)

def result (l : List (Label X Y)) := scan (key x y a b) (value x y a b) l

theorem length (l : List (Label X Y)) : (result x y a b l).length = l.length + 1 :=
  List.length_scanl

theorem source_run (l : List (Node X Y))
    (ordered : l.Pairwise (fun i j => Evaluator.point x y i ≤ Evaluator.point x y j)) :
    (l.map Sum.inl).Pairwise (before (key x y a b)) := by
  apply List.pairwise_map.mpr
  exact ordered.imp fun h => ⟨b.source_mono h,fun _ => le_rfl⟩

theorem request_run (l : List (Node X Y))
    (ordered : l.Pairwise (fun i j => Evaluator.point x y i ≤ Evaluator.point x y j)) :
    (l.map Sum.inr).Pairwise (before (key x y a b)) := by
  apply List.pairwise_map.mpr
  exact ordered.imp fun h => ⟨b.request_mono h,fun _ => le_rfl⟩

variable [Fintype X] [Fintype Y]

/-- Vector identity for one simultaneous query. In particular the proof
does not run an independent scan for each output label. -/
theorem simultaneous (l r : List (Label X Y)) (j : Node X Y)
    (order : (l ++ .inr j :: r).Pairwise (before (key x y a b)))
    (nd : (l ++ .inr j :: r).Nodup) (all : ∀ i, i ∈ l ++ .inr j :: r) :
    (if b.enabled (Evaluator.point x y j) then
      ((result x y a b (l ++ .inr j :: r))[l.length+1]'(by simp [length])).2 else 0) =
      fun k : Fin (a.p+1) => Evaluator.moment x y a b (Evaluator.point x y j) k.val := by
  have e := answer (source x y a b) (request x y a b) (powers x y a b) l r j order nd all
  unfold result key value
  rw [e]
  funext k
  rw [Evaluator.moment,Evaluator.support,sum_filter]
  by_cases h : b.enabled (Evaluator.point x y j) = true
  · rw [if_pos h]
    simp only [Finset.sum_apply]
    apply sum_congr rfl
    intro i _
    simp [Band.link_iff,h,source,request,powers,ite_apply]
  · simp [h,Band.link_iff]

end Shared
end Fourier.Fmm
