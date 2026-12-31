import Fourier.StaircaseMeetingCharge

/-!
# Walking across a compact edge without a record oracle

Load only the selected edge bits by CNOT, perform a move, and unload
the very same bits. The selected addresses and the direction are public.
The cache wires are reused by the crossing processor.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Reversible Exterior.Batch Cauchy Cauchy.Control
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Young.StripSeed Strip Port.HandOff

section Read

variable {k r q : ℕ} (f : Fin k ↪ Fin q) (u : Fin k → Fin r)

def dest := f.trans (front q r)

theorem disjoint (i j : Fin k) : Fin.natAdd q (u i) ≠ dest f (r := r) j := by
  simp [dest,front,Fin.ext_iff]
  omega

def read : Circuit (q+r) :=
  lower (toggles (dest f) (Fin.natAdd q ∘ u) (disjoint f u) (List.finRange k))

theorem read_cost : (read f u).length = k := by
  rw [read,toggles_cost,List.length_finRange]

theorem run (v : Bits r) :
    Runs v (read f u) (Writer.literal f (v ∘ u)) := by
  apply of_basis
  intro x
  rw [Writer.literal_eval,basis,read,ket,eval_lower_basis]
  apply congrArg (EuclideanSpace.basisFun _ ℂ)
  funext j
  cases j using Fin.addCases with
  | right i =>
    rw [untouched _ _ _ _ _ _ (fun t _ => by simp [dest,front,Fin.ext_iff];omega),
      Fin.append_right,Fin.append_right]
  | left i =>
    rw [Fin.append_left]
    by_cases e : ∃ l, f l = i
    · obtain ⟨l,rfl⟩ := e
      rw [mask,fill_apply]
      have h := touched (dest f) (Fin.natAdd q ∘ u) (disjoint f u) (List.finRange k)
        (List.nodup_finRange _) (Fin.append x v) l (by simp)
      simpa only [dest,front,Function.Embedding.coe_trans,Function.Embedding.coeFn_mk,
        Function.comp_apply,Fin.append_right,Fin.append_left] using h
    · have w : ∀ t ∈ List.finRange k, i.castAdd r ≠ dest f (r := r) t := fun t _ he =>
        e ⟨t,Fin.castAdd_injective _ _ he.symm⟩
      rw [mask,fill_outside _ _ _ _ e,untouched _ _ _ _ _ _ w,Fin.append_left]

theorem pad_mask {m : ℕ} (e : q ≤ m) (x : Bits q) (v : Bits k) :
    mask (f.trans (Source.wires e)) (Source.pad e x) v =
      Source.pad e (mask f x v) := by
  funext j
  by_cases active : ∃ i, f.trans (Source.wires e) i = j
  · obtain ⟨i,rfl⟩ := active
    rw [mask,fill_apply,Function.Embedding.trans_apply,Source.pad_wire,Source.pad_wire,mask,fill_apply]
  rw [mask,fill_outside _ _ _ _ active]
  by_cases inBank : j.val < q
  · obtain ⟨i,rfl⟩ : ∃ i, j = Source.wires e i := ⟨⟨j.val,inBank⟩,rfl⟩
    rw [Source.pad_wire,Source.pad_wire,mask,fill_outside _ _ _ _
      (fun ⟨l,h⟩ => active ⟨l,by rw [← h];rfl⟩)]
  rw [Source.pad_outside _ _ _ (not_lt.mp inBank),Source.pad_outside _ _ _ (not_lt.mp inBank)]

end Read

variable {a : FiniteExterior.Plan} {h q r b : ℕ} (hd : 0 < a.d)
    (fit : Port.HandOff.count a ≤ q) (u : Fin (length a h) → Fin r)

def resident (x : Bits (one a)) := Source.pad fit (cold a x)
def state (x : Bits (one a)) (v : Bits r) :=
  ket (Fin.append (resident fit x) v)

def prepare := read ((wire a h).trans (Source.wires fit)) u

theorem ready (x : Bits (one a)) (v : Bits r) (s : Orientation) (C : Finset Contents.Cell)
    (e : v ∘ u = packet a h b s C) :
    eval (prepare fit u) (state fit x v) =
      ket (Fin.append (Source.pad fit (loaded a x C.card (clipped a b h s C))) v) := by
  have p := run ((wire a h).trans (Source.wires fit)) u v (ket (resident fit x))
  rw [basis,Writer.literal_eval,basis,e,resident,pad_mask,load] at p
  exact p

def climb : Circuit (q+r) :=
  prepare fit u ++ place (front q r) (place (Source.wires fit) (up a hd)) ++
    reverse (prepare fit u)

theorem gates : (climb hd fit u).length ≤ 44000*a.K*a.D^3 := by
  rw [climb,List.length_append,List.length_append,reverse_length,place_length,place_length,
    prepare,read_cost]
  have bound : length a h ≤ 10*a.K*a.D^3 := by
    apply (size a h).trans
    exact Nat.mul_le_mul (by have := a.positive;omega) (by
      have : a.d ≤ a.D := by have := a.depth;omega
      exact this.trans (le_self_pow₀ a.size_pos (by decide)))
  linarith only [bound,cost a hd,Nat.zero_le (a.K*a.D^3)]

variable {D E : YoungDiagram} {A B : ListAt a} {s : Orientation}

private theorem raised {k m : ℕ} (h : k ≤ m) (C : Circuit k) (x y : Bits k)
    (e : eval C (ket x) = ket y) (side : Bits r) :
    eval (place (front m r) (place (Source.wires h) C))
      (ket (Fin.append (Source.pad h x) side)) = ket (Fin.append (Source.pad h y) side) := by
  apply Port.Phase.side
  have f := Source.run h C (ket x)
  rw [e] at f
  simp only [ket,Source.embed_basis] at f
  exact f

private theorem sandwich {n : ℕ} {U V : Circuit n} {x y w z : State n}
    (start : eval U x = w) (stop : eval U y = z) (act : eval V w = z) :
    eval (U ++ V ++ reverse U) x = y := by
  rw [eval_append,eval_reverse,eval_append,start,act,← stop,LinearIsometryEquiv.symm_apply_apply]

set_option maxHeartbeats 1300000 in
private theorem turn {F : Edges a} {n : ℕ} (ha : Normal D A) (hb : Normal E B)
    (g : Grows a D E F) (bound : E.card < 2^a.d) (room : Nat.sqrt (2*E.card) ≤ a.K-1)
    (eq : n = E.card-D.card) :
    eval (up a hd) (ket (loaded a (code a D A) n F)) = ket (loaded a (code a E B) n F) := by
  have p := Port.HandOff.move hd ha hb g bound room
  rw [up,eval_append,eq]
  exact Eq.trans (congrArg (eval _) p) (reorder_at _ _ _ _)

private theorem apply_up (x y : Bits (one a)) (side : Bits r) (s : Orientation)
    (C : Finset Contents.Cell) (e : side ∘ u = packet a h b s C)
    (act : eval (up a hd) (ket (loaded a x C.card (clipped a b h s C))) =
      ket (loaded a y C.card (clipped a b h s C))) :
    eval (climb hd fit u) (state fit x side) = state fit y side := by
  unfold climb
  exact @sandwich (q+r) (prepare fit u) (place (front q r) (place (Source.wires fit) (up a hd))) _ _ _ _
    (ready (b := b) fit u x side s C e) (ready (b := b) fit u y side s C e)
    (raised fit (up a hd) (loaded a x C.card (clipped a b h s C))
      (loaded a y C.card (clipped a b h s C)) act side)

set_option maxHeartbeats 1650000 in
theorem climb_at (ha : Normal D A) (hb : Normal E B) (v : Valid s D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K-1) (bits : b < 2^a.d) (le : E.card-D.card ≤ h)
    (side : Bits r) (e : side ∘ u = packet a h b s (E.cells \ D.cells)) :
    eval (climb hd fit u) (state fit (code a D A) side) = state fit (code a E B) side := by
  have g := clipped_grows (a := a) (b := b) (h := h) v cap (room.trans (Nat.sub_le _ _)) bits le
  have eq : (E.cells \ D.cells).card = E.card-D.card :=
    Finset.card_sdiff_of_subset (YoungDiagram.cells_subset_iff.mpr v.le)
  have w := turn (F := clipped a b h s (E.cells \ D.cells)) (n := (E.cells \ D.cells).card) hd ha hb g (cap.trans_lt bits) room eq
  exact apply_up (a := a) (q := q) (r := r) (h := h) (b := b) hd fit u
    (code a D A) (code a E B) side s (E.cells \ D.cells) e w

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
