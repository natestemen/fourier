import Fourier.StaircaseStripRelabel

/-!
# A fixed-length output tape and a shared strip register

The wire permutation for letter j interchanges its eventual position
and the sampler's output field. All other positions can be arbitrary.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Tape
open CliffordT CliffordT.Boolean FiniteExterior Strip

variable (b m r d : ℕ) {h : ℕ} (j : Fin h)
abbrev words (h d : ℕ) := Fin h → Bits (d+1)
abbrev front (b h d : ℕ) := h*(d+1)+b
abbrev count (b m r h d : ℕ) := Shift.width m (front b h d) r d

def entry (t : Fin (h*(d+1))) : Fin (count b m r h d) :=
  Shift.old m (front b h d) r d ((((t.castAdd b).castAdd 2).castAdd (Record.side r d)).castAdd
    (Record.side r d))

theorem entry_val (t : Fin (h*(d+1))) : (entry b m r d t).val = t.val := rfl

def ports : Ports (d+1) (count b m r h d) where
  left := ⟨fun i => entry b m r d (finProdFinEquiv (j,i)),by
    intro i k hk
    have e := congrArg Fin.val hk
    simp only [entry_val] at e
    exact (Prod.mk.inj (finProdFinEquiv.injective (Fin.ext e))).2⟩
  right := Column.line _ _
  apart i k := by
    have l := (finProdFinEquiv (j,i)).isLt
    have t : h*(d+1) ≤ Record.size (front b h d) r d + m := by
      unfold Record.size Record.fixed front
      omega
    intro e
    have z := congrArg Fin.val e
    simp only [entry_val,Column.line,Function.Embedding.coeFn_mk,Fin.val_natAdd] at z
    omega

variable {b r d} {a : Plan} (D : Stock a r) (p : Bits b) (s : Orientation)
    (w : words h a.d) (v : Bits (a.d+1))

def header : Bits (front b h a.d) := Fin.append (Bank.flatten w) p

theorem at_entry (i : Fin (a.d+1)) (q : Bits (a.d+1)) :
    Shift.state m D (header p w) s q ((ports b m r a.d j).left i) = w j i := by
  simp only [ports,Function.Embedding.coeFn_mk,entry,Shift.previous,Record.bits,
    Fin.append_left,Record.base,header,Bank.flatten_at]

theorem at_end (i : Fin (a.d+1)) (q : Bits (a.d+1)) :
    Shift.state m D (header p w) s q ((ports b m r a.d j).right i) = q i :=
  Fin.append_right _ _ i

theorem fixed (t : Fin (count b m r h a.d)) (out : t ∉ Set.range (ports b m r a.d j).left)
    (stop : t ∉ Set.range (ports b m r a.d j).right) (q : Bits (a.d+1)) :
    Shift.state m D (header p (Function.update w j v)) s q t =
      Shift.state m D (header p w) s v t := by
  cases t using Fin.addCases with
  | right i => exact (stop ⟨i,rfl⟩).elim
  | left t =>
    cases t using Fin.addCases with
    | right i => simp only [Shift.state,Fin.append_left,Fin.append_right]
    | left t =>
      simp only [Shift.state,Fin.append_left,Record.bits,Record.base,header]
      cases t using Fin.addCases with
      | right i => simp only [Fin.append_right]
      | left t =>
        cases t using Fin.addCases with
        | right i => simp only [Fin.append_left,Fin.append_right]
        | left t =>
          cases t using Fin.addCases with
          | right i => simp only [Fin.append_left,Fin.append_right]
          | left t =>
            cases t using Fin.addCases with
            | right i => simp only [Fin.append_left,Fin.append_right]
            | left t =>
              obtain ⟨⟨l,k⟩,rfl⟩ := finProdFinEquiv.surjective t
              have ne : l ≠ j := by
                rintro rfl
                exact out ⟨k,rfl⟩
              simp only [Fin.append_left,Bank.flatten_at,Function.update_of_ne ne]

theorem remap (free : w j = fun _ => false) :
    Shift.state m D (header p (Function.update w j v)) s (fun _ => false) ∘
      (ports b m r a.d j).remap = Shift.state m D (header p w) s v := by
  funext t
  by_cases l : t ∈ Set.range (ports b m r a.d j).left
  · obtain ⟨i,rfl⟩ := l
    rw [Function.comp_apply,Ports.first,at_end,at_entry,free]
  by_cases e : t ∈ Set.range (ports b m r a.d j).right
  · obtain ⟨i,rfl⟩ := e
    rw [Function.comp_apply,Ports.last,at_entry,Function.update_self,at_end]
  rw [Function.comp_apply,Ports.other _ _ l e]
  exact fixed m j D p s w v t l e _

abbrev wires (a : Plan) (b r h : ℕ) := Signed.wires a (front b h a.d) r

def block (a : Plan) (b r : ℕ) (j : Fin h) : Ports (a.d+1) (wires a b r h) :=
  (ports b (Device.extent a) r a.d j).lift
    ((Nat.le_add_right _ (Sample.work a)).trans (Nat.le_succ _))

def frame : State (wires a b r h) := Pack.clean D (header p w) s (fun _ => false)

theorem move (free : w j = fun _ => false) :
    (block a b r j).move (frame D p s (Function.update w j v)) =
      Pack.clean D (header p w) s v := by
  have e := (ports b (Device.extent a) r a.d j).move_digit (u := Sample.work a)
    ((Nat.le_add_right _ _).trans (Nat.le_succ _))
    (Shift.state (Device.extent a) D (header p (Function.update w j v)) s (fun _ => false))
  rw [remap _ _ _ _ _ _ _ free] at e
  exact e

end Fourier.Staircase.Peel.Tape
